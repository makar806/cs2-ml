"""Real scheduler/controller entry points, synthetic frames and fake OS input."""
import io
from types import SimpleNamespace
import pytest
from test_mvp_emitter import engine, authorize_weapon
import live_mvp as live
from mvp_core import Detection, Settings
from mvp_zone_aim import ZoneController
from mvp_recorded_aim import RecordedMotionPlan


def rig(monkeypatch,tmp_path):
    e=engine(monkeypatch,tmp_path)
    e.fire=True
    e.settings=Settings(fire_policy='zone',stop_before_shot=False,head_filter='one_euro')
    e.controller=ZoneController(e.settings)
    e.controller.distance_fire=True
    e.controller.weapon_aim_point='body'
    e.motion=RecordedMotionPlan()
    e.spray=live.AKSpray(e.settings.sensitivity)
    e.spray_button=5
    e.physical_keys=SimpleNamespace(ctrl_generation=0,held=False)
    e.physical_keys.ctrl_down=lambda:e.physical_keys.held
    e.physical_keys.left_ctrl_down=lambda:e.physical_keys.held
    e.clock=[1.]
    e.keys=set()
    e.keyboard=[]
    e.log=io.StringIO()
    monkeypatch.setattr(live.time,'perf_counter',lambda:e.clock[0])
    monkeypatch.setattr(live,'key_down',e.keys.__contains__)
    monkeypatch.setattr(live,'set_key',lambda key,down:e.keyboard.append((key,down)))
    authorize_weapon(e,1.)
    return e


@pytest.mark.parametrize('arm_key,fire_key', [(0x77,0x78), (0x74,ord('K'))])
def test_real_input_loop_hotkeys_focus_return_and_cleanup(monkeypatch,tmp_path,arm_key,fire_key):
    from collections import deque
    from queue import Queue
    from threading import Event
    import mvp_windows
    e=rig(monkeypatch,tmp_path)
    e.arm_key,e.fire_key=arm_key,fire_key
    e.armed=False
    e.ready=True
    e.async_logs=False
    e.pipeline='full'
    e.messages=Queue()
    e.packets=Queue()
    e.worker=SimpleNamespace(is_alive=lambda:True)
    e.worker_stop=Event()
    e.worker_active=Event()
    e.mouse.timings=deque()
    observer=e.physical_keys
    closed=[]
    observer.close=lambda:closed.append(True)
    monkeypatch.setattr(mvp_windows,'PhysicalKeys',lambda:observer)
    # F8, F9 off/on, F7, Alt+Tab, return without F8, F8, F6.
    keys=[arm_key,fire_key,fire_key,0x76,None,None,arm_key,0x75]
    expected=[(True,True),(True,False),(True,True),(True,True),
              (False,True),(False,True),(True,True),(False,True)]
    index=[0]
    monkeypatch.setattr(live.USER,'GetAsyncKeyState',lambda key:1 if key==keys[index[0]] else 0)
    monkeypatch.setattr(live,'foreground',lambda hwnd:index[0]!=4)
    def tick():
        assert (e.armed,e.fire)==expected[index[0]]
        if index[0]==3:
            assert e.controller.locked is None
        index[0]+=1
        e.clock[0]+=.05
    e.mouse.tick=tick
    e.inputs()
    assert index[0]==len(keys) and e.stop.is_set() and e.worker_stop.is_set()
    assert not e.state['input_error'] and not e.armed and e.mouse.released
    assert closed==[True] and e.physical_keys is None


def observe(e,at,x=640,y=360,height=100,ammo=30,head_score=.99,visible=True):
    e.clock[0]=at
    authorize_weapon(e,at,ammo)
    d=Detection(0,.99,(x-20,y-height*.43,x+20,y+height*.57),
                (x,y-height*.33),head_score)
    a=e.controller.step([d] if visible else [],1280,720,at,at,
                        enabled=True,foreground=True,fire=e.fire)
    if not a.get('target_loss_until'):
        e.zone_context=dict(size=(1280,720),rect=(0,0,1280,720)) if a.get('target') else None
    return a


def observe_spray(e, at, **kwargs):
    # With a 100px box this puts the head/box-center midpoint at (640, 360).
    return observe(e, at, y=373, **kwargs)


def start_manual_spray(e, *, y=373, head_score=.99):
    observe(e, .96, y=y, head_score=head_score)
    e.keys.add(5)
    e.send_pending(e.log, 1)
    observe(e, 1., y=y, head_score=head_score)
    e.send_pending(e.log, 2)


@pytest.mark.parametrize('draw,count',[(0.,1),(.499,1),(.5,2),(.999,2)])
def test_sample_once_per_series_and_never_hold_automatically(monkeypatch,tmp_path,draw,count):
    e=rig(monkeypatch,tmp_path)
    draws=[]
    monkeypatch.setattr('mvp_zone_aim.random',lambda:draws.append(draw) or draw)
    for i in range(20):
        observe(e,1+i*.05)
        if i==0:
            assert e.controller.opening_taps==count
        e.send_pending(e.log,i)
    assert len(draws)==1
    assert len([v for v in e.mouse.events if v[2]])>=3
    assert not e.mouse.holds


def test_pair_cadence_uses_successful_input_time(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.9)
    original=e.mouse.act
    def delayed(*args,**kwargs):
        original(*args,**kwargs)
        e.clock[0]+=.04
    e.mouse.act=delayed
    observe(e,1.)
    e.send_pending(e.log,1)
    assert e.controller.last_shot==pytest.approx(1.04)
    observe(e,1.2)
    e.send_pending(e.log,2)
    assert e.state['shots']==1
    observe(e,1.241)
    e.send_pending(e.log,3)
    assert e.state['shots']==2 and not e.mouse.holds


def test_kill_cancels_second_and_stale_frame_cannot_fire(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.9)
    observe(e,1.)
    e.send_pending(e.log,1)
    assert e.controller.release_after_confirmed_kill(1.05)
    e.release_fire(automatic_only=True,reason='visual_kill')
    e.clock[0]=1.21
    e.send_pending(e.log,2)
    assert e.state['shots']==1
    e.controller.retired=[]
    observe(e,1.3)
    e.clock[0]=1.41
    e.send_pending(e.log,3)
    assert e.state['shots']==1


def test_mouse4_rising_edge_only_and_wall_spray(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    e.keys.add(5)
    for at in (1.,1.01,1.02):
        e.clock[0]=at
        e.send_pending(e.log,1)
    assert e.spray.enabled and len(e.mouse.holds)==1 and e.spray.wall_mode
    e.keys.clear()
    e.send_pending(e.log,1)
    e.keys.add(5)
    e.send_pending(e.log,1)
    assert not e.spray.enabled and e.spray.started is None
    e.send_pending(e.log,1)
    assert len(e.mouse.holds)==1


@pytest.mark.parametrize('button', [5, 6, ord('J')])
def test_manual_spray_can_wait_for_hud_and_toggle_with_f8_off(monkeypatch,tmp_path,button):
    from threading import Event
    from mvp_weapon_state import WeaponState
    e = rig(monkeypatch,tmp_path)
    e.armed = False
    e.fire = False
    e.spray_buttons = (5, 6) if button in (5,6) else (button,)
    e.worker_manual = Event()
    ready = dict(e.weapons.sample)
    e.weapons = WeaponState()
    e.keys.add(button)
    e.send_pending(e.log,1)
    assert not e.mouse.holds and e.worker_manual.is_set()
    e.update_weapon(ready,1.)
    e.send_pending(e.log,2)
    assert e.spray.wall_mode and len(e.mouse.holds)==1 and not e.armed
    e.keys.clear()
    e.send_pending(e.log,3)
    e.keys.add(button)
    e.send_pending(e.log,4)
    assert not e.worker_manual.is_set() and e.spray.started is None


def test_automatic_spray_uses_one_draw_and_survives_short_packet_gap(monkeypatch,tmp_path):
    e = rig(monkeypatch,tmp_path)
    e.controller.mixed_fire = True
    draws = []
    monkeypatch.setattr('mvp_zone_aim.random',lambda:draws.append(1) or .25)
    assert observe_spray(e,1.)['fire_mode']=='spray'
    e.send_pending(e.log,1)
    assert len(e.mouse.holds)==1 and not e.spray.manual
    e.clock[0] = 1.14
    e.send_pending(e.log,2)
    assert e.spray.started==1.
    assert observe_spray(e,1.16)['fire_mode']=='spray'
    e.send_pending(e.log,3)
    assert e.spray.started==1. and len(draws)==1
    e.clock[0] = 1.37
    e.send_pending(e.log,4)
    assert e.spray.started is None and e.mouse.released


def test_mixed_mode_keeps_taps_for_other_half_of_draw(monkeypatch,tmp_path):
    e = rig(monkeypatch,tmp_path)
    e.controller.mixed_fire = True
    draws = iter((.5,.75))
    monkeypatch.setattr('mvp_zone_aim.random',lambda:next(draws))
    assert observe(e,1.)['fire_mode']=='opening'
    e.send_pending(e.log,1)
    observe(e,1.21)
    e.send_pending(e.log,2)
    assert observe(e,1.33)['fire_mode']=='tap'
    assert e.state['shots']==2 and not e.mouse.holds


def test_active_spray_holds_last_point_only_until_40ms_after_miss(monkeypatch,tmp_path):
    e = rig(monkeypatch,tmp_path)
    e.controller.release_on_loss = True
    e.controller.mixed_fire = True
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.25)
    observe_spray(e,1.)
    e.send_pending(e.log,1)
    assert len(e.mouse.holds)==1
    e.spray.correction=lambda *args:(0,0)
    e.spray.follow=lambda *args:pytest.fail('Moved toward an unobserved target')
    miss=observe(e,1.065,visible=False)
    assert miss['target_loss_until']==pytest.approx(1.105)
    e.send_pending(e.log,2)
    e.clock[0]=1.104
    e.send_pending(e.log,2)
    assert e.spray.started==1. and e.controller.locked is not None
    e.clock[0]=1.1051
    e.send_pending(e.log,2)
    assert e.mouse.released and e.spray.started is None and e.controller.locked is None
    observe(e,1.132,x=900)
    assert e.controller.acquired_at==1.132 and e.controller.locked.head[0]==900


def test_tap_can_finish_during_grace_but_never_fires_after_expiry(monkeypatch,tmp_path):
    e = rig(monkeypatch,tmp_path)
    e.controller.release_on_loss = True
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.9)
    observe(e,1.)
    e.send_pending(e.log,1)
    observe(e,1.15)
    observe(e,1.18,visible=False)
    e.clock[0]=1.20
    e.send_pending(e.log,2)
    assert e.state['shots']==2 and len(e.mouse.holds)==0
    e.clock[0]=1.23
    e.send_pending(e.log,2)
    assert e.state['shots']==2 and e.controller.locked is None


def test_return_before_deadline_keeps_same_lock(monkeypatch,tmp_path):
    e = rig(monkeypatch,tmp_path)
    e.controller.release_on_loss = True
    observe(e,1.)
    miss=observe(e,1.03,visible=False)
    repeat=observe(e,1.05,visible=False)
    assert repeat['target_loss_until']==miss['target_loss_until']
    observe(e,1.06)
    e.clock[0]=1.071
    e.send_pending(e.log,3)
    assert e.controller.acquired_at==1. and e.controller.target_loss_until is None


def test_ak_uses_head_for_taps_and_midpoint_for_mouse4(monkeypatch,tmp_path):
    e = rig(monkeypatch,tmp_path)
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.9)
    e.update_weapon(e.weapons.sample, 1.)
    t = observe(e,1.,y=393)
    assert t['aim_point'] == 'head'
    assert e.controller.zone_geometry(1.,body=True)['center'] == (640,393)
    e.send_pending(e.log,1)
    assert e.state['shots'] == 1 and not e.mouse.holds
    e.keys.add(5)
    e.send_pending(e.log,2)
    assert not e.mouse.holds
    action=observe(e,1.04,y=393)
    assert action['aim_point']=='head_body_midpoint'
    assert e.controller.zone_geometry(1.04,spray=True)['center'] == (640,380)
    e.send_pending(e.log,3)
    assert not e.mouse.holds
    e.controller.acknowledge(0, 110, 1280, 720)
    e.send_pending(e.log,4)
    assert len(e.mouse.holds) == 1 and not e.spray.wall_mode


@pytest.mark.parametrize('axis,delta',[(0,30),(1,30),(0,-30),(1,-30)])
def test_manual_spray_follows_current_midpoint_in_both_directions(monkeypatch,tmp_path,axis,delta):
    e=rig(monkeypatch,tmp_path)
    start_manual_spray(e)
    # Isolate following from the unchanged wall recoil profile.
    e.spray.correction=lambda *args:(0,0)
    center=[640,373]
    center[axis]+=delta
    observe(e,1.033,*center)
    e.send_pending(e.log,2)
    assert e.mouse.events[-1][axis]*delta>0


def test_weak_head_and_enemy_crouch_move_body_down(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    start_manual_spray(e,y=360,head_score=.1)
    e.spray.correction=lambda *args:(0,0)
    a=observe(e,1.033,y=380,height=85,head_score=.1)
    assert a['target'] is not None and a['aim_point']=='body'
    e.send_pending(e.log,2)
    assert e.mouse.events[-1][1]>0


def test_ctrl_transfer_does_not_release_users_key(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    e.controller.mixed_fire=True
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.2)
    observe_spray(e,1.)
    e.send_pending(e.log,1)
    observe_spray(e,2.01)
    e.send_pending(e.log,2)
    assert e.keyboard==[(0xA2,True)]
    e.physical_keys.held=True
    e.physical_keys.ctrl_generation+=1
    observe_spray(e,2.02)
    e.send_pending(e.log,3)
    e.disarm()
    assert e.keyboard==[(0xA2,True)]
    assert e.physical_keys.held


def test_user_ctrl_release_is_not_undone_by_auto_crouch(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    e.physical_keys.held=True
    e.controller.mixed_fire=True
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.2)
    observe_spray(e,1.)
    e.send_pending(e.log,1)
    e.physical_keys.held=False
    e.physical_keys.ctrl_generation+=1
    observe_spray(e,2.1)
    e.send_pending(e.log,2)
    assert not e.keyboard and e.spray.started==1.


def test_stance_preserves_recoil_phase():
    profile=live.AKSpray(.97)
    reference=live.AKSpray(.97,crouch_scale=1.)
    profile.start(1.,True,None)
    reference.start(1.,True,None)
    for i in range(1,201):
        t=i*.005
        assert profile.correction(t)==reference.correction(t)
    assert profile.correction(1.,True)==(0,0)
    assert profile.correction(1.,False)==(0,0)
    assert profile.started==1. and profile.elapsed==1.
    for i in range(201,401):
        profile.correction(i*.005,True)
        reference.correction(i*.005)
    assert profile.sent[1]<reference.sent[1]


def test_manual_repeat_needs_observed_reload_and_fresh_aim_point(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    start_manual_spray(e)
    observe_spray(e,4.06,ammo=0)
    e.send_pending(e.log,2)
    assert e.spray.awaiting_reload and len(e.mouse.holds)==1
    observe(e,8.,ammo=0)
    e.send_pending(e.log,3)
    assert len(e.mouse.holds)==1
    observe(e,8.1,ammo=0)
    e.send_pending(e.log,4)
    observe(e,8.6,ammo=30,visible=False)
    e.send_pending(e.log,5)
    assert len(e.mouse.holds)==1
    observe_spray(e,8.7,ammo=30)
    e.send_pending(e.log,6)
    assert len(e.mouse.holds)==2


def test_same_target_restarts_after_profile_ends_with_rounds_remaining(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    e.controller.mixed_fire=True
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.20)
    observe_spray(e,1.,ammo=30)
    e.send_pending(e.log,1)
    assert e.spray.started==1. and not e.spray.manual
    observe_spray(e,4.06,ammo=30)
    e.send_pending(e.log,2)
    assert not e.spray.awaiting_reload and len(e.mouse.holds)==1
    target=e.controller.acquired_at
    observe_spray(e,4.30,ammo=30)
    e.send_pending(e.log,3)
    assert len(e.mouse.holds)==1
    observe_spray(e,4.55,ammo=30)
    e.send_pending(e.log,4)
    assert len(e.mouse.holds)==2 and e.spray.target==target==1.


def test_spray_uses_impact_point_and_tracks_fast_horizontal_motion():
    import math
    from mvp_geometry import rotate_geometry
    settings = Settings(sensitivity=.97)
    spray = live.AKSpray(settings.sensitivity)
    spray.start(1.,True,None)
    spray.integral = (150.,280.)
    screen_center=(640.,360.)
    _,impact=rotate_geometry((639,359,641,361),screen_center,*spray.integral,
                              (1280,720),settings.sensitivity,settings.fov_4_3)
    dx,dy=spray.follow(.02,impact,(0.,0.),(1280,720),settings)
    assert math.hypot(dx,dy)<=1
    dx,dy=spray.follow(.04,impact,(360.,0.),(1280,720),settings)
    assert dx > 30 and abs(dy)<=1


def test_standalone_manual_spray_matches_standing_profile_and_runs_once(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    e.armed=False
    reference = live.AKSpray(e.settings.sensitivity)
    reference.start(1., True, None)
    e.spray.follow=lambda *args:pytest.fail('Standalone spray should only apply recoil')
    e.keys.add(5)
    e.send_pending(e.log,1)
    assert e.spray.wall_mode
    for t in (1.2, 2.01, 2.6, 3.3, 3.9, 4.02):
        e.clock[0]=t
        authorize_weapon(e,t)
        reference.correction(t-1.)
        e.send_pending(e.log,2)
        assert e.spray.sent==reference.sent
        assert not e.keyboard
    for t in (4.06, 4.6, 5.0):
        e.clock[0]=t
        authorize_weapon(e,t)
        e.send_pending(e.log,3)
    assert e.mouse.released and len(e.mouse.holds)==1 and not e.spray.enabled


def test_active_spray_tolerates_brief_unreadable_hud_but_stops_on_empty(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    start_manual_spray(e)
    e.clock[0]=1.07
    e.weapons.sample['weapon_reloading']=None
    e.send_pending(e.log,2)
    assert e.spray.started==1.
    e.clock[0]=1.09
    authorize_weapon(e,1.09,0)
    e.send_pending(e.log,3)
    assert e.spray.started is None and e.spray.awaiting_reload and e.mouse.released


@pytest.mark.parametrize('field,value',[
    ('weapon_name',None),('weapon_name','weapon_deagle'),('weapon_name','weapon_knife'),
    ('weapon_name','weapon_hegrenade'),('weapon_zoom',1),('weapon_zoom',2),
    ('weapon_ammo',None),('weapon_ammo',0),('weapon_reloading',True),
])
def test_unknown_weapon_reload_and_zoom_cannot_use_ak(monkeypatch,tmp_path,field,value):
    e=rig(monkeypatch,tmp_path)
    observe(e,1.)
    e.weapons.sample[field]=value
    e.send_pending(e.log,1)
    e.keys.add(5)
    e.send_pending(e.log,2)
    assert not e.mouse.events


def test_manual_input_error_disarms_and_releases(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    def fail(*args,**kwargs):
        raise OSError('simulated input rejection')
    e.mouse.act=fail
    e.keys.add(5)
    e.send_pending(e.log,1)
    assert not e.armed and not e.spray.enabled and e.mouse.released


def test_right_ctrl_does_not_leave_synthetic_left_ctrl_stuck(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    e.controller.mixed_fire=True
    monkeypatch.setattr('mvp_zone_aim.random',lambda:.2)
    observe_spray(e,1.)
    e.send_pending(e.log,1)
    observe_spray(e,2.01)
    e.send_pending(e.log,2)
    e.physical_keys.held=True
    e.physical_keys.left_ctrl_down=lambda:False
    e.physical_keys.ctrl_generation+=1
    observe_spray(e,2.02)
    e.send_pending(e.log,3)
    assert e.keyboard==[(0xA2,True),(0xA2,False)]
    e.disarm()
    assert e.physical_keys.held


def test_stopping_spray_discards_queued_aim_and_requires_fresh_frame(monkeypatch,tmp_path):
    e=rig(monkeypatch,tmp_path)
    start_manual_spray(e)
    action=observe_spray(e,1.03,x=670)
    e.motion.begin(action,(1280,720),(0,0,1280,720),1.03,1.03,.1)
    assert e.motion.pending
    e.release_fire(reason='manual_toggle')
    assert e.motion.pending is None and e.controller.zone is None
    assert e.controller.last_shot==1.03
    count=len(e.mouse.events)
    e.keys.clear()
    e.clock[0]=1.04
    e.send_pending(e.log,2)
    assert len(e.mouse.events)==count
