"""跟踪每次真实图片绘制的裁剪与透明状态，不把无关文字裁剪扩散到整页。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import logging
import math
from typing import TypedDict

import pymupdf


_log = logging.getLogger(__name__)
_mupdf = getattr(pymupdf, "mupdf", None)
_Device = getattr(_mupdf, "FzDevice2", object)
_CALLBACKS = (
    "fill_image", "fill_image_mask", "clip_path", "clip_stroke_path",
    "clip_text", "clip_stroke_text", "clip_image_mask", "pop_clip",
    "begin_group", "end_group", "begin_mask", "end_mask", "begin_tile", "end_tile",
)


class ImagePaint(TypedDict):
    bbox: tuple[float, float, float, float]
    visible_bbox: tuple[float, float, float, float]
    transform: tuple[float, float, float, float, float, float]
    width: int
    height: int
    alpha: float
    visible: bool
    needs_composite: bool


@dataclass(slots=True)
class _Clip:
    kind: str
    bounds: tuple
    image_id: int = 0
    transform: tuple = ()


def _rect(value) -> tuple[float, float, float, float]:
    result = tuple(float(getattr(value, name)) for name in ("x0", "y0", "x1", "y1"))
    if not all(math.isfinite(v) for v in result):
        raise ValueError("non-finite drawing bounds")
    return result


def _contains(outer, inner) -> bool:
    # 同一个矩形经过两条浮点路径计算时可有极小差异；容差仍远小于输出像素。
    epsilon = 1e-4
    return (outer[0] <= inner[0] + epsilon and outer[1] <= inner[1] + epsilon
            and outer[2] >= inner[2] - epsilon and outer[3] >= inner[3] - epsilon)


def _intersect(first, second) -> tuple[float, float, float, float]:
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    return (x0, y0, max(x0, min(first[2], second[2])), max(y0, min(first[3], second[3])))


def _callback(method):
    """SWIG 回调边界不能可靠地传播异常，失败后停止收集并让上层回退。"""
    @wraps(method)
    def guarded(self, *args):
        if self.failed:
            return 0
        try:
            return method(self, *args)
        except Exception:
            self.failed = True
            _log.debug("图片绘制状态回调失败：%s", method.__name__, exc_info=True)
            return 0
    return guarded


class _ImageStateDevice(_Device):
    def __init__(self):
        super().__init__()
        self.images: list[ImagePaint] = []
        self.clips = []
        self.groups = []
        self.masks = []
        self.tiles = 0
        self.unsupported = False
        self.failed = False
        for name in _CALLBACKS:
            getattr(self, "use_virtual_" + name)()

    def _record(self, image, ctm, alpha, *, stencil=False):
        # 蒙版构建过程中的灰度图不属于页面插图；这里只复制值，不持有 C 指针。
        if self.masks:
            return
        bbox = _rect(_mupdf.ll_fz_transform_rect(_mupdf.fz_unit_rect, ctm))
        transform = tuple(float(getattr(ctm, name)) for name in "abcdef")
        alpha = float(alpha)
        if not all(math.isfinite(v) for v in (*transform, alpha)):
            raise ValueError("non-finite image transform or alpha")
        composite = stencil or alpha != 1
        visible = alpha > 0 and bbox[2] > bbox[0] and bbox[3] > bbox[1]
        visible_bbox = bbox
        own_mask = getattr(image, "mask", None)
        own_mask_id = int(own_mask.this) if own_mask else 0
        for clip in self.clips:
            # MuPDF 也用 clip_image_mask 实现图片自带的 SMask / Mask；导出器能保留
            # 这个蒙版的原始透明像素。只豁免同一个 C 对象和同一放置变换，不误放外部蒙版。
            intrinsic = (clip.kind == "image-mask" and clip.image_id == own_mask_id
                         and clip.transform == transform)
            if not intrinsic:
                composite |= clip.kind != "rect" or not _contains(clip.bounds, bbox)
            visible_bbox = _intersect(visible_bbox, clip.bounds)
        for group_alpha, blendmode, knockout in self.groups:
            composite |= group_alpha != 1 or blendmode != "Normal" or knockout
            visible &= group_alpha > 0
        visible &= visible_bbox[2] > visible_bbox[0] and visible_bbox[3] > visible_bbox[1]
        self.images.append({
            "bbox": bbox, "visible_bbox": visible_bbox, "transform": transform,
            "width": int(image.w), "height": int(image.h), "alpha": alpha,
            "visible": bool(visible), "needs_composite": bool(composite),
        })

    @_callback
    def fill_image(self, ctx, image, ctm, alpha, color_params):
        self._record(image, ctm, alpha)

    @_callback
    def fill_image_mask(self, ctx, image, ctm, colorspace, color, alpha, color_params):
        self._record(image, ctm, alpha, stencil=True)

    @_callback
    def clip_path(self, ctx, path, even_odd, ctm, scissor):
        kind = "rect" if _mupdf.ll_fz_path_is_rect(path, ctm) else "path"
        self.clips.append(_Clip(kind, _rect(_mupdf.ll_fz_bound_path(path, None, ctm))))

    @_callback
    def clip_stroke_path(self, ctx, path, stroke, ctm, scissor):
        self.clips.append(_Clip("stroke-path", _rect(_mupdf.ll_fz_bound_path(path, stroke, ctm))))

    @_callback
    def clip_text(self, ctx, text, ctm, scissor):
        self.clips.append(_Clip("text", _rect(scissor)))

    @_callback
    def clip_stroke_text(self, ctx, text, stroke, ctm, scissor):
        self.clips.append(_Clip("stroke-text", _rect(scissor)))

    @_callback
    def clip_image_mask(self, ctx, image, ctm, scissor):
        self.clips.append(_Clip("image-mask", _rect(scissor), int(image.this),
                                tuple(float(getattr(ctm, name)) for name in "abcdef")))

    @_callback
    def pop_clip(self, ctx):
        self.clips.pop()

    @_callback
    def begin_group(self, ctx, bounds, colorspace, isolated, knockout, blendmode, alpha):
        self.groups.append((float(alpha), _mupdf.fz_blendmode_name(blendmode), bool(knockout)))

    @_callback
    def end_group(self, ctx):
        self.groups.pop()

    @_callback
    def begin_mask(self, ctx, bounds, luminosity, colorspace, color, color_params):
        self.masks.append(_rect(bounds))

    @_callback
    def end_mask(self, ctx, *args):
        # end_mask 切换到用蒙版裁剪；相应 pop_clip 由 MuPDF 在恢复状态时发出。
        self.clips.append(_Clip("softmask", self.masks.pop()))

    @_callback
    def begin_tile(self, ctx, *args):
        # 图案回调只绘制一个单元，无法据此还原所有放置位置，整页交给保守回退。
        self.unsupported = True
        self.tiles += 1
        return 0

    @_callback
    def end_tile(self, ctx):
        self.tiles -= 1
        if self.tiles < 0:
            raise ValueError("tile stack underflow")


def trace_images(page) -> list[ImagePaint] | None:
    """返回按绘制顺序排列的真实图片状态，能力不足或解析失败时返回 None。

    bbox/transform 是 MuPDF 绘制坐标，调用前应先消除页面 Rotate。
    visible_bbox 是图片和所有活动裁剪外框的累计交集，不推断曲线内部面积。
    visible=False 只表示明确不可见；True 不保证未被后绘制内容遮住。
    TextPage 也会把渐变矢量转成 image_info，这些不在本结果内，因此调用方
    必须按 bbox/transform 匹配，不能把两个列表按下标直接配对。
    """
    required = ("FzMatrix", "FzCookie", "fz_run_page", "fz_close_device",
                "ll_fz_transform_rect", "fz_unit_rect", "ll_fz_bound_path",
                "ll_fz_path_is_rect", "fz_blendmode_name")
    if (_Device is object or any(not hasattr(_mupdf, name) for name in required)
            or any(not hasattr(_Device, "use_virtual_" + name) for name in _CALLBACKS)):
        return None
    device = None
    failed = False
    try:
        device = _ImageStateDevice()
        _mupdf.fz_run_page(page.this, device, _mupdf.FzMatrix(), _mupdf.FzCookie())
    except Exception:
        failed = True
        _log.debug("无法跟踪页面图片绘制状态", exc_info=True)
    finally:
        if device is not None:
            try:
                _mupdf.fz_close_device(device)
            except Exception:
                failed = True
                _log.debug("关闭图片状态设备失败", exc_info=True)
    if (failed or device is None or device.failed or device.unsupported
            or device.clips or device.groups or device.masks or device.tiles):
        return None
    return device.images
