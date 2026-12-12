"""Calibrated CPU HUD reader; no second capture, OCR service or game API.

Templates are local screenshot crops with provenance. Missing/ambiguous data
stays unknown. This intentionally cannot guess readiness from a reload timer.
"""
import json
from pathlib import Path
import cv2
import numpy as np
from mvp_weapon_visual import WeaponVisual, normalized
from mvp_weapon_policy import aim_point_for_weapon


def crop(image, rect):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = rect
    return image[round(y1*h):round(y2*h), round(x1*w):round(x2*w)]


def white_mask(image):
    if image.size == 0:
        return np.zeros((1, 1), np.uint8)
    if image.ndim == 2:
        return (image > 190).astype(np.uint8)*255
    # Calibrated white/blue HUD; exclude bright yellow background lettering.
    b,g,r=cv2.split(image.astype(np.int16))
    return ((image.max(axis=2)>190)&(b>=r*.85)).astype(np.uint8)*255


def dice(a, b):
    return 2*np.logical_and(a, b).sum()/max(1, a.sum()+b.sum())


def glyph_holes(glyph):
    contours, hierarchy = cv2.findContours(glyph.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    return sum(parent >= 0 and cv2.contourArea(contour) >= glyph.size*.02
               for contour, (_, _, _, parent) in zip(contours, hierarchy[0]))


def detail(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = gray.astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 2.)


class HudTemplate:
    def __init__(self, path, spec):
        self.roi = spec['search_roi']
        self.size = tuple(spec['search_size'])
        self.threshold = float(spec['threshold'])
        if (len(self.roi) != 4 or not 0 <= self.roi[0] < self.roi[2] <= 1
                or not 0 <= self.roi[1] < self.roi[3] <= 1
                or len(self.size) != 2 or not 0 < self.threshold <= 1):
            raise ValueError(f'Invalid HUD template search: {path}')
        extra = spec.get('variants', 0)
        if type(extra) is not int or not 0 <= extra <= 8:
            raise ValueError(f'Invalid HUD template count: {path}')
        paths = [path, *(path.with_stem(f'{path.stem}-{i}') for i in range(1, extra + 1))]
        self.templates = []
        for file in paths:
            template = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
            if (template is None or min(template.shape) < 3 or template.std() < 1
                    or template.shape[1] > self.size[0] or template.shape[0] > self.size[1]):
                raise ValueError(f'Invalid HUD template: {file}')
            self.templates.append(detail(template))

    def matches(self, image):
        search = crop(image, self.roi)
        if search.size == 0:
            return False
        if (search.shape[1], search.shape[0]) != self.size:
            search = cv2.resize(search, self.size)
        search = detail(search)
        for template in self.templates:
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            if cv2.minMaxLoc(scores)[1] >= self.threshold:
                return True
        return False


class HudReader:
    def __init__(self, directory, interval=.08):
        self.directory = Path(directory)
        self.interval = interval
        self.at = None
        self.result = {}
        self.config = {}
        self.digits = []
        self.palette_digits = []
        self.states = []
        self.labels = {}
        self.ready_templates = {}
        self.visual_weapon = None
        self.ready_frames = 0
        self.aspect = None
        self.status = 'hud_calibration_missing'
        path = self.directory/'manifest.json'
        if path.exists():
            self.config = json.loads(path.read_text(encoding='utf-8'))
            if self.config.get('schema_version') != 1:
                raise ValueError('Unsupported HUD calibration')
            if not self.config.get('provenance'):
                raise ValueError('HUD calibration needs screenshot provenance')
            for key in ('ammo_roi','state_roi'):
                rect = self.config[key]
                if len(rect) != 4 or not (0 <= rect[0] < rect[2] <= 1
                                          and 0 <= rect[1] < rect[3] <= 1):
                    raise ValueError(f'Invalid HUD rectangle: {key}')
            for digit in range(10):
                path=self.directory/f'digit-{digit}.png'
                image = cv2.imread(str(path), 0) if path.exists() else None
                if image is not None:
                    self.digits.append((digit, normalized(image)))
            if self.config.get('ammo_style') == 'warm':
                self.palette_digits = [(d,t,glyph_holes(t)) for d,t in self.digits]
            for state in ('ready','reloading'):
                path=self.directory/f'{state}.png'
                image=cv2.imread(str(path),0) if path.exists() else None
                if image is not None:
                    self.states.append((state,cv2.resize(image,(64,32))>127))
            visual = self.config.get('visual')
            if visual:
                self.aspect = float(visual['aspect'])
                if not 0 < self.aspect < float('inf'):
                    raise ValueError('Invalid HUD aspect ratio')
                for name, spec in visual['labels'].items():
                    if aim_point_for_weapon(name) is None:
                        raise ValueError(f'Unknown HUD weapon label: {name}')
                    self.labels[name] = HudTemplate(self.directory/f'label-{name}.png', spec)
                for name, spec in visual.get('ready', {}).items():
                    if name not in self.labels:
                        raise ValueError(f'Visual readiness needs a weapon label: {name}')
                    self.ready_templates[name] = HudTemplate(self.directory/f'pose-{name}.png', spec)
            has_readiness = bool(self.ready_templates) if self.labels else len(self.states) == 2
            self.status = 'hud_ready' if len(self.digits) == 10 and has_readiness else 'hud_calibration_incomplete'
        self.icons = WeaponVisual(self.directory/'weapons', interval=0.)

    def read_ammo(self, image):
        if len(self.digits) != 10:
            return None
        image = crop(image, self.config['ammo_roi'])
        if self.config.get('ammo_style') == 'warm':
            if image.size == 0:
                return None
            b, g, r = cv2.split(image.astype(np.int16))
            warm = (r > 190) & (r-b > 45) & (g > 155)
            cool = (b > 190) & (b-r > 20) & (g > 145)
            readings = {value for mask in (warm, cool)
                        if (value := self.read_palette_ammo(mask.astype(np.uint8))) is not None}
            return readings.pop() if len(readings) == 1 else None
        mask = white_mask(image)
        if mask.shape[0] < 3 or mask.shape[1] < 3:
            return None
        columns = np.any(mask, axis=0)
        spans = []
        start = None
        for x, present in enumerate(np.r_[columns, False]):
            if present and start is None:
                start = x
            elif not present and start is not None:
                spans.append((start, x))
                start = None
        if not 1 <= len(spans) <= 2:
            return None
        value = 0
        for left, right in spans:
            sample = normalized(mask[:, left:right])
            scores = sorted(((dice(sample, t), digit) for digit, t in self.digits), reverse=True)
            if scores[0][0] < .88 or scores[0][0]-scores[1][0] < .08:
                return None
            value = value*10+scores[0][1]
        return value if value <= 30 else None

    def read_palette_ammo(self, mask):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        components = sorted((x,y,w,h,k) for k,(x,y,w,h,area) in enumerate(stats)
                            if k and h > mask.shape[0]*.46 and area > mask.size*.048)
        if not 1 <= len(components) <= 2:
            return None
        value = 0
        for x,y,w,h,k in components:
            glyph = normalized((labels[y:y+h,x:x+w]==k).astype(np.uint8)*255)
            holes = glyph_holes(glyph)
            scores = sorted(((dice(glyph,t),d) for d,t,n in self.palette_digits if n==holes),reverse=True)
            if not scores or scores[0][0]<.88 or (len(scores)>1 and scores[0][0]-scores[1][0]<.055):
                return None
            value = value*10+scores[0][1]
        return value if value <= 30 else None

    def update(self, image, at):
        if self.at is not None and 0 <= at-self.at < self.interval:
            return dict(self.result)
        if self.at is None or not 0 <= at-self.at <= .35:
            self.visual_weapon = None
            self.ready_frames = 0
        self.at = at
        if self.labels:
            weapon, reloading = self.read_visual_state(image)
        else:
            icon = self.icons.update(image, at)
            weapon = icon['weapon_name'] if self.config else None
            reloading = self.read_legacy_state(image) if weapon else None
        ammo = self.read_ammo(image) if self.config and weapon else None
        # AK has no optical zoom. Unknown weapons, including both sniper zoom
        # levels, are blocked rather than applying unverified sensitivity.
        zoom = 0 if weapon == 'weapon_ak47' else None
        self.result = dict(weapon_name=weapon, weapon_sample_at=at,
                           weapon_ammo=ammo, weapon_zoom=zoom,
                           weapon_reloading=reloading,
                           weapon_hud_status=self.status)
        return dict(self.result)

    def read_visual_state(self, image):
        h, w = image.shape[:2]
        names = []
        if h and abs(w/h-self.aspect) <= .01:
            names = [name for name, template in self.labels.items() if template.matches(image)]
        name = names[0] if len(names) == 1 else None
        if name != self.visual_weapon:
            self.ready_frames = 0
        self.visual_weapon = name
        ready = self.ready_templates.get(name)
        if ready is not None and ready.matches(image):
            self.ready_frames = min(self.ready_frames + 1, 2)
        else:
            self.ready_frames = 0
        return name, False if self.ready_frames == 2 else None

    def read_legacy_state(self, image):
        if len(self.states) != 2:
            return None
        mask = white_mask(crop(image, self.config['state_roi']))
        sample = cv2.resize(mask, (64, 32)) > 127
        scores = sorted(((dice(sample, t), state) for state, t in self.states), reverse=True)
        if scores[0][0] >= .94 and scores[0][0]-scores[1][0] >= .08:
            return scores[0][1] == 'reloading'
        return None
