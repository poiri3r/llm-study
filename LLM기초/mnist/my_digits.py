import os
import glob
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import TensorDataset


def to_mnist_canvas(path):
    """그림 파일 1장 → MNIST 형식의 28x28 배열 (0~255, 검은 배경에 흰 글씨)"""
    img = Image.open(path).convert("L")
    if np.array(img).mean() > 127:                   # 흰 배경이면 반전
        img = ImageOps.invert(img)
    arr = np.array(img).astype(np.float32)

    ys, xs = np.nonzero(arr > 50)                    # 숫자 영역만 잘라내기
    if len(xs) == 0:
        raise ValueError(f"{path}: 숫자를 찾지 못했습니다.")
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = arr.shape                                 # 긴 쪽을 20픽셀로 축소
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(arr.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)

    canvas = np.zeros((28, 28), dtype=np.float32)    # 28x28 가운데에 붙이기
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = np.array(small)

    yy, xx = np.indices(canvas.shape)                # 무게중심을 가운데로
    total = canvas.sum()
    cy, cx = (yy * canvas).sum() / total, (xx * canvas).sum() / total
    canvas = np.roll(canvas, (round(14 - cy), round(14 - cx)), axis=(0, 1))

    return canvas.clip(0, 255)


def load_my_digits(folder="my_digits"):
    """폴더의 이미지들을 전처리해서 TensorDataset으로 묶기"""
    paths = sorted(glob.glob(os.path.join(folder, "*.png")))
    canvases, labels, used_paths = [], [], []

    for path in paths:
        name = os.path.basename(path)
        if not name[0].isdigit():
            print(f"건너뜀 (파일 이름이 숫자로 시작하지 않음): {name}")
            continue
        canvases.append(to_mnist_canvas(path))
        labels.append(int(name[0]))
        used_paths.append(path)

    X = torch.from_numpy(np.stack(canvases)).float() / 255.0   # [N, 28, 28], 0~1   (ToTensor 역할)
    X = (X - 0.1307) / 0.3081                                  # 학습 때와 같은 정규화 (Normalize 역할)
    X = X.unsqueeze(1)                                         # [N, 1, 28, 28]     (채널 축)
    y = torch.tensor(labels, dtype=torch.long)                 # [N]

    # 전처리 결과를 한 줄로 이어 붙여 저장 (확인용)
    strip = np.concatenate(canvases, axis=1).astype(np.uint8)
    Image.fromarray(strip).resize((strip.shape[1] * 4, 28 * 4), Image.NEAREST).save("test2_preview.png")

    return TensorDataset(X, y), used_paths


if __name__ == "__main__":
    test2_set, paths = load_my_digits()
    print(f"이미지 수: {len(test2_set)}")
    X, y = test2_set.tensors
    print(f"X: {tuple(X.shape)}, y: {y.tolist()}")
    print(f"값 범위: {X.min():.4f} ~ {X.max():.4f}")