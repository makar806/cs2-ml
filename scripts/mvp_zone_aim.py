"""Dynamic circular firing zone and bounded predictive local-demo control."""
import math
from random import random
from mvp_core import Detection, box_iou
from mvp_recorded_aim import RecordedController, make_head_filter
from mvp_geometry import rotate_geometry

SHOT_INTERVAL = .25
OPENING_INTERVAL = .20
TARGET_LOSS_GRACE = .040
INPUT_STEP_SECONDS = .004
MAX_TRACKING_RATE_DEG_S = 145.
TRACKING_RESPONSE_SECONDS = .042
MOTION_CONFIRMATION_GRACE = .080
AXIS_STEP_FRACTIONS = (.95, .26)


def observed_velocity(samples, radius, scale, box_size):
    """Lead only motion confirmed by two consistent, time-stamped displacements."""
    if len(samples)<3:
        return (0., 0.)
    first, previous, latest = samples
    earlier_dt = previous[0]-first[0]
    recent_dt = latest[0]-previous[0]
    if not (.006 <= earlier_dt <= .16 and .006 <= recent_dt <= .16):
        return (0., 0.)
    velocity = []
    for axis, (limit, fraction) in enumerate(zip((1000.,540.), AXIS_STEP_FRACTIONS)):
        first_shift = previous[1][axis]-first[1][axis]
        second_shift = latest[1][axis]-previous[1][axis]
        max_step = max(14.*scale,box_size[axis]*fraction)
        first_speed, second_speed = first_shift/earlier_dt, second_shift/recent_dt
        confirmed = (first_shift*second_shift > 0
                     and max(abs(first_shift),abs(second_shift)) <= max_step
                     and abs(first_shift+second_shift) >= max(1.5*scale,radius*.35)
                     and abs(first_speed-second_speed) <= max(32*scale,.9*max(abs(first_speed),abs(second_speed))))
        speed = (first_shift+second_shift)/(earlier_dt+recent_dt) if confirmed else 0.
        velocity.append(max(-limit*scale,min(limit*scale,speed)))
    return tuple(velocity)


def project_point(point, velocity, seconds, limit):
    dx,dy = (v*seconds for v in velocity)
    gain = min(1.,limit/max(1e-9,math.hypot(dx,dy)))
    return point[0]+dx*gain,point[1]+dy*gain

class MotionEstimate:
    """Keep confirmed motion briefly when a frame drops motion evidence."""

    def __init__(self):
        self.confirmed = [None, None]

    def velocity(self, samples, radius, scale, box_size):
        if len(samples) < 3:
            self.confirmed = [None, None]
            return (0., 0.)
        at, point = samples[-1]
        previous_at, previous_point = samples[-2]
        speeds = list(observed_velocity(samples, radius, scale, box_size))
        for axis, speed in enumerate(speeds):
            if speed:
                self.confirmed[axis] = (at, speed)
                continue
            previous = self.confirmed[axis]
            if previous is None:
                continue
            confirmed_at, confirmed_speed = previous
            age = at-confirmed_at
            shift = point[axis]-previous_point[axis]
            max_shift = max(14.*scale, box_size[axis]*AXIS_STEP_FRACTIONS[axis])
            reversed_motion = shift*confirmed_speed < 0 and abs(shift) > max(3*scale, .65*radius)
            if (not .006 <= at-previous_at <= .16 or not 0 < age < MOTION_CONFIRMATION_GRACE
                    or abs(shift) > max_shift or reversed_motion):
                self.confirmed[axis] = None
                continue
            speeds[axis] = confirmed_speed*(1-age/MOTION_CONFIRMATION_GRACE)
        return tuple(speeds)


class ZoneController(RecordedController):
    def reset(self):
        super().reset()
        self.zone=None
        self.target_loss_until = None
        self.observation_interval=.033
        self.accepted_at=None
        self.recovery_sample=None
        self.handoff_sample=None
        self.distance_target=None
        self.distance_band=None
        self.opening_taps=0
        self.series_mode='tap'
        self.body_fallback=False
        self.body_filter = make_head_filter(self.settings.head_filter)
        self.head_motion = MotionEstimate()
        self.body_motion = MotionEstimate()
        self.manual_spray_requested = getattr(self, 'manual_spray_requested', False)
        self.weapon_aim_point = getattr(self,'weapon_aim_point',None)

    def tracking_detection(self, detection, *, for_rebase=False):
        if not getattr(self, 'distance_fire', False):
            return detection
        x1,y1,x2,y2 = detection.box
        hx,hy = detection.head
        if (detection.head_score >= self.settings.head_confidence
                and x1 <= hx <= x2 and y1 <= hy <= y1 + .45*(y2-y1)):
            return detection
        # This point is only for association. Firing uses the visible torso.
        anchor = ((x1+x2)*.5, y1+.12*(y2-y1))
        score = self.settings.head_confidence
        if for_rebase:
            score = detection.head_score if 0 <= detection.head_score < score else 0.
        return Detection(detection.cls, detection.score, detection.box, anchor,
                         score)

    def recover_target(self, detections, width, height, now, captured_at):
        previous = self.recovery_sample
        self.recovery_sample = None
        held = self.projected_locked or self.locked
        if held is None or self.lock_size != (width, height):
            return None, None

        choices = self.eligible_choices(detections, width, height, now)
        held_height = held.box[3] - held.box[1]
        radius = min(100 * width/1280, held_height)
        nearby = [d for _, d in choices
                  if math.dist(held.head, d.head) <= radius
                  and .75 * held_height <= d.box[3]-d.box[1] <= 1.33 * held_height]
        if nearby:
            # A plausible same target takes precedence over any new target.
            if len(nearby) != 1 or nearby[0].cls != self.settings.enemy:
                return None, None
            candidate = nearby[0]
            mode = 'reassociate'
        else:
            resized = []
            for _, d in choices:
                height_ratio = (d.box[3]-d.box[1]) / held_height
                head_radius = max(10*width/1280, min(20*width/1280,
                                  .22*min(held_height, d.box[3]-d.box[1])))
                if (d.cls == self.settings.enemy and .28 <= height_ratio <= 3.6
                        and box_iou(held.box,d.box) >= .10
                        and math.dist(held.head,d.head) <= head_radius):
                    resized.append(d)
            if len(resized) != 1:
                return None, None
            candidate = resized[0]
            mode = 'box_resize'

        count = 1
        if previous:
            old, source, streak, old_mode = previous
            if old_mode == mode and 0 < captured_at-source <= .15 and box_iou(old.box, candidate.box) >= .30:
                count = streak + 1
        self.recovery_sample = (candidate, captured_at, count, mode)
        if count >= (2 if mode == 'box_resize' else 3):
            return candidate, mode
        return None, None

    def set_head_filter(self, mode):
        super().set_head_filter(mode)
        self.zone=None
        self.body_filter = make_head_filter(mode)

    def restart_series(self):
        self.distance_target=None
        self.opening_taps=0
        self.zone=None

    def zone_geometry(self, now, *, body=False, spray=False):
        z=self.zone
        if z is None or now<z['source'] or now>=self.zone_deadline():return None
        if spray and not z['aiming_spray']:
            return None
        frozen = self.target_loss_until is not None
        dt=0 if frozen else max(0,now-z['accepted'])
        geometry = z['body'] if body else z
        if geometry is None:
            return None
        center=tuple(geometry['center'][i]+geometry['velocity'][i]*dt for i in (0,1))
        return dict(center=center,radius=geometry['radius'],size=z['size'],source=z['source'],
                    velocity=(0.,0.) if frozen else geometry['velocity'])

    def zone_deadline(self):
        if self.target_loss_until is not None:
            return self.target_loss_until
        return self.zone['source']+self.settings.max_age

    def expire_target_loss(self, now):
        if self.target_loss_until is None or now < self.target_loss_until:
            return False
        retired = self.retired
        self.reset()
        self.retired = retired
        return True

    def handoff_target(self, detections, width, height, at):
        """Require a new, stable target near the crosshair and no match for the old one."""
        previous, self.handoff_sample = self.handoff_sample, None
        old = self.projected_locked or self.locked
        if old is None:
            return None
        choices = self.eligible_choices(detections, width, height, at)
        outside = (old.box[2] < 0 or old.box[0] > width
                   or old.box[3] < 0 or old.box[1] > height)
        if outside:
            return 'target_left_view'
        if not getattr(self, 'allow_target_handoff', False):
            return None
        scale = width / 1280
        old_height = old.box[3] - old.box[1]
        if any(box_iou(old.box, d.box) >= .12 or
               math.dist(old.head, d.head) <= min(80*scale, old_height*.65)
               for _, d in choices):
            return None
        nearest = sorted(((distance, d) for distance, d in choices if d.cls == self.settings.enemy),
                         key=lambda item: item[0])
        if not nearest:
            return None
        distance, new = nearest[0]
        old_distance = math.dist(old.head, (width/2, height/2))
        if (distance > 110*scale or old_distance < distance + 65*scale
                or math.dist(old.head, new.head) < 90*scale
                or (len(nearest)>1 and nearest[1][0] - distance < 18*scale)):
            return None
        self.handoff_sample = (new, at)
        if previous:
            candidate, source = previous
            if 0 < at-source <= .16 and box_iou(candidate.box, new.box) >= .28:
                return 'distinct_centered_target'
        return None

    def zone_fire_ready(self, now, *, spray=False, manual=False):
        z=self.zone_geometry(now, spray=spray)
        if z is None:
            return False
        impact_at = tuple(p+v*INPUT_STEP_SECONDS for p,v in zip(z['center'],z['velocity']))
        return ((manual or (self.zone['fire'] and now>=self.last_shot+self.zone['interval']))
                and math.dist(impact_at,(z['size'][0]/2,z['size'][1]/2))<=z['radius'])

    def can_emit_shot(self, source, now):
        return bool(self.zone and self.zone['source']==source and self.zone_fire_ready(now))

    def shot_emitted(self, at):
        # Cadence starts at successful submission, never at decision preparation.
        self.last_shot=at
        self.shot_sent=False

    def tap_emitted(self):
        if self.zone and self.zone['fire_mode']=='opening':
            self.opening_taps -= 1
            # End the sampled opening; further shots remain single taps and
            # require another fresh observation. There is no automatic spray.
            if self.opening_taps == 0:
                self.zone = None

    def acknowledge(self, dx, dy, width, height):
        super().acknowledge(dx,dy,width,height)
        self.body_filter.acknowledge(dx,dy,(width,height),self.settings)
        if self.zone:
            for geometry in (self.zone, self.zone.get('body')):
                if geometry is None:
                    continue
                point=geometry['center'];x,y=point
                moved=rotate_geometry((x-1,y-1,x+1,y+1),point,dx,dy,(width,height),self.settings.sensitivity,self.settings.fov_4_3)
                if moved is None:
                    self.zone=None
                    break
                geometry['center']=moved[1]

    def step(self,detections,width,height,now,captured_at,*,enabled,foreground,fire):
        tracking = [self.tracking_detection(d) for d in detections]
        weak_heads = {d.box for d, normalized in zip(detections,tracking) if d is not normalized}
        detections = tracking
        action=super().step(detections,width,height,now,captured_at,enabled=enabled,foreground=foreground,fire=False)
        recovery_mode = None
        handoff = None
        if action['reason'] == 'target_temporarily_lost':
            candidate, recovery_mode = self.recover_target(detections, width, height, now, captured_at)
            if candidate is not None:
                self.projected_locked = candidate
                self.head_filter.clear()
                self.body_filter.clear()
                self.course = None
                self.accepted_at = None
                action = super().step([candidate], width, height, now, captured_at,
                                      enabled=enabled, foreground=foreground, fire=False)
                fire = False
            else:
                if getattr(self, 'release_on_loss', False):
                    if self.target_loss_until is None:
                        self.target_loss_until = now+TARGET_LOSS_GRACE
                    return dict(action,fire_policy='zone',target_loss_until=self.target_loss_until)
                handoff = self.handoff_target(detections, width, height, captured_at)
                if handoff is not None:
                    retired = self.retired
                    self.reset()
                    self.retired = retired
                    action = super().step(detections,width,height,now,captured_at,
                                          enabled=enabled,foreground=foreground,fire=False)
        else:
            self.recovery_sample = None
            self.handoff_sample = None
        target=action.get('target')
        if target is not None:
            self.target_loss_until = None
        if target is None or 'estimated_head' not in action:
            self.zone=None
            return dict(action,shoot=False,fire_policy='zone',target_handoff=handoff)
        scale=width/1280;bw=target.box[2]-target.box[0];bh=target.box[3]-target.box[1]
        fire_mode = None
        interval = SHOT_INTERVAL
        manual_spray = getattr(self, 'distance_fire', False)
        if manual_spray:
            if self.distance_target != self.acquired_at or self.distance_band is None:
                self.distance_target = self.acquired_at
                height_ratio = bh / height
                self.distance_band = 'far' if height_ratio <= .05 else 'near' if height_ratio >= .50 else 'middle'
                self.series_mode = 'spray' if getattr(self, 'mixed_fire', False) and random() < .5 else 'tap'
                self.opening_taps = (1 if random() < .5 else 2) if self.series_mode == 'tap' else 0
                self.body_filter.clear()
                self.body_fallback = False
            self.body_fallback = target.box in weak_heads
            fire_mode = self.series_mode if self.series_mode == 'spray' else ('opening' if self.opening_taps else 'tap')
            interval = OPENING_INTERVAL if self.opening_taps else SHOT_INTERVAL
        radius=max(.5*scale,min(bw*.14,bh*.055))
        aiming_spray = fire_mode == 'spray' or self.manual_spray_requested
        body = (aiming_spray or self.weapon_aim_point == 'body' or self.body_fallback
                or (fire_mode is None and self.settings.aim_point=='body'))
        body_radius = max(.5*scale,min(bw*.22,bh*.12))
        if body:
            radius = body_radius
        age=max(0,now-captured_at)
        box_size=(bw,bh)
        head_samples = () if self.body_fallback else self.head_filter.samples
        velocity=self.head_motion.velocity(head_samples, radius, scale, box_size)
        point=action['estimated_head']
        # Reject one-frame positional lag as a reason to fire outside the circle:
        # firing center is the observed keypoint projected only by source age.
        observed=self.previous
        lead_limit=max(16.*scale,bw*1.2)
        body_geometry = None
        aim_point = 'body' if body else 'head'
        if body or manual_spray:
            body_center = (target.box[0]+bw*.5, target.box[1]+bh*.43)
            filtered_body, _ = self.body_filter.observe(body_center, captured_at, body_radius)
            body_velocity = self.body_motion.velocity(self.body_filter.samples, body_radius, scale, box_size)
            body_geometry = dict(center=project_point(filtered_body,body_velocity,age,lead_limit),
                                 velocity=body_velocity,radius=body_radius)
            if aiming_spray and not self.body_fallback:
                filtered_center = (filtered_body[0], filtered_body[1]+bh*.07)
                box_center = (body_center[0], target.box[1]+bh*.50)
                point = tuple((head+base)*.5 for head,base in zip(point,filtered_center))
                observed = tuple((head+base)*.5 for head,base in zip(observed,box_center))
                velocity = tuple((head+torso)*.5 if head*torso > 0 else torso or head
                                 for head,torso in zip(velocity,body_velocity))
                aim_point = 'head_body_midpoint'
            elif body:
                point, velocity, observed = filtered_body, body_velocity, body_center
        center=project_point(observed,velocity,age,lead_limit)
        if self.accepted_at is not None and 0<now-self.accepted_at<.2:
            self.observation_interval=.7*self.observation_interval+.3*(now-self.accepted_at)
        self.accepted_at=now
        # Movement can bridge detector intervals; firing still expires at max_age.
        motion_age=max(.18,self.settings.max_age)
        moving = math.hypot(*velocity) >= 35*scale
        horizon=min(.10,max(.05,self.observation_interval*1.5),
                    max(.001,motion_age-age-INPUT_STEP_SECONDS))
        if action['tracking']:
            # A new observation replaces an in-flight movement. Reserve one
            # input tick so its final segment can be sent before that update.
            horizon=min(horizon,max(.018,.97*self.observation_interval-INPUT_STEP_SECONDS))
        prediction_time=age+horizon+INPUT_STEP_SECONDS
        future=project_point(point,velocity,prediction_time,lead_limit)
        cross=(width/2,height/2)
        gain=1-math.exp(-horizon/TRACKING_RESPONSE_SECONDS)
        if not moving and math.dist(center,cross) <= 3*radius:
            gain *= .65
        pixels=[]
        for i in (0,1):
            endpoint = future[i]-cross[i]
            current = center[i]-cross[i]
            axis_gain = max(gain,.83) if abs(velocity[i])>=120*scale else gain
            desired = current*axis_gain + (endpoint-current)*.87
            pixels.append(math.copysign(min(abs(desired),abs(endpoint)),endpoint)
                          if desired*endpoint>0 else 0.)
        focal=height/(2*math.tan(math.radians(self.settings.fov_4_3)/2)*.75)
        factor=1/(max(.01,self.settings.sensitivity)*.022)
        dx=round(math.degrees(math.atan2(pixels[0],focal))*factor)
        dy=round(math.degrees(math.atan2(pixels[1],math.hypot(focal,pixels[0])))*factor)
        dx=max(-self.settings.max_step,min(self.settings.max_step,dx));dy=max(-self.settings.max_step,min(self.settings.max_step,dy))
        if action['tracking']:
            max_counts=MAX_TRACKING_RATE_DEG_S*horizon*factor
            pace=min(1.,max_counts/max(1.,math.hypot(dx,dy)))
            dx,dy=round(dx*pace),round(dy*pace)
        inside=math.dist(center,cross)<=radius
        if inside and not moving:dx=dy=0
        self.zone=dict(center=center,radius=radius,size=(width,height),source=captured_at,accepted=now,velocity=velocity,fire=fire,fire_mode=fire_mode,interval=interval,body=body_geometry,aiming_spray=aiming_spray,aim_point=aim_point)
        return dict(action,dx=dx,dy=dy,shoot=False,reason='inside_fire_zone' if inside else 'predictive_zone_aim',
                    recovered_lone_target=recovery_mode == 'reassociate', recovery_mode=recovery_mode,
                    target_handoff=handoff,
                    fire_policy='zone',fire_mode=fire_mode,body_fallback=self.body_fallback,aim_point=aim_point,
                    zone_center=center,zone_radius_px=radius,zone_inside=inside,
                    prediction_time_ms=prediction_time*1000,prediction_point=future,
                    prediction_velocity_px_s=velocity,
                    observation_interval_ms=self.observation_interval*1000,
                    movement_duration=horizon if dx or dy else 0,motion_max_age=motion_age,
                    motion_key=(self.acquired_at,aim_point),
                    moving_axes=tuple(abs(v)>=35*scale and v*d>0 for v,d in zip(velocity,(dx,dy))),
                    shot_sent=False,shot_interval=interval,shot_ready=self.zone_fire_ready(now),
                    fire_checks=dict(zone_inside=inside,fresh_source=0<=now-captured_at<=self.settings.max_age,
                                     cadence_ready=now>=self.last_shot+interval,fire_enabled=fire))
