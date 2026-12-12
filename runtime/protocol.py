import cv2
import numpy as np
import torch

@torch.inference_mode()
def raw_prediction(model, image):
    # Keep both resize stages of the recorded V18 comparisons.
    if image.shape != (720, 1280, 3):
        raise ValueError(image.shape)
    prepared = cv2.resize(image[:, 160:1120], (1440, 1080), interpolation=cv2.INTER_LINEAR)
    height, width = prepared.shape[:2]
    ratio = 1280/max(height, width)
    rw, rh = round(width*ratio), round(height*ratio)
    padded_w, padded_h = (rw+31)//32*32, (rh+31)//32*32
    left, top = round((padded_w-rw)/2-.1), round((padded_h-rh)/2-.1)
    resized = cv2.resize(prepared, (rw, rh), interpolation=cv2.INTER_LINEAR)
    tensor = np.full((1, 3, padded_h, padded_w), 114/255, dtype=np.float32)
    np.multiply(resized[:, :, ::-1].transpose(2, 0, 1), 1/255,
                out=tensor[0, :, top:top+rh, left:left+rw], casting='unsafe')
    parameter = next(model.parameters())
    result = model(torch.from_numpy(tensor).to(device=parameter.device, dtype=parameter.dtype))[0]
    result = result.float().cpu().numpy()
    if result.shape[1] != 10:
        raise ValueError(f'Expected the V18/V19 pose layout with ten channels. Got {result.shape}')
    return result, (width, height), ratio, (left, top)

def boxes_for(output, original, ratio, pad):
    rows = np.asarray(output)[0].T
    width, height = original
    left, top = pad
    boxes = np.empty((len(rows), 4), dtype=np.float32)
    boxes[:, 0] = np.clip((rows[:, 0]-rows[:, 2]*.5-left)/ratio, 0, width)
    boxes[:, 1] = np.clip((rows[:, 1]-rows[:, 3]*.5-top)/ratio, 0, height)
    boxes[:, 2] = np.clip((rows[:, 0]+rows[:, 2]*.5-left)/ratio, 0, width)
    boxes[:, 3] = np.clip((rows[:, 1]+rows[:, 3]*.5-top)/ratio, 0, height)
    return boxes
