"""Additional local face-swap backends for ReActor Forge.

Model contracts and landmark templates follow the public ReSwapper/HyperSwap
implementations in Gourieff/ComfyUI-ReActor (reactor_core/inswap.py and
reactor_core/hyperswap.py). Existing InsightFace INSwapper remains untouched.
"""
import cv2
import numpy as np


_ARCFACE = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
], dtype=np.float32)
_FFHQ = np.array([
    [84.87, 105.94], [171.13, 105.94], [128.00, 146.66],
    [96.95, 188.64], [159.05, 188.64],
], dtype=np.float32)


def model_family(path):
    import os
    name = os.path.basename(path).lower()
    if name.startswith("reswapper") and name.endswith(".onnx"):
        return "ReSwapper"
    if name.startswith("hyperswap") and name.endswith(".onnx"):
        return "HyperSwap"
    return "InsightFace"


def _embedding(face):
    embedding = getattr(face, "normed_embedding", None)
    if embedding is None:
        embedding = getattr(face, "embedding", None)
    if embedding is None:
        raise ValueError("Source face has no identity embedding")
    vector = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    if vector.shape != (1, 512) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite 512-dimensional face embedding")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("Source identity embedding is empty")
    return vector / norm


def _landmarks(face):
    for attr in ("kps", "landmark_5"):
        value = getattr(face, attr, None)
        if value is not None:
            pts = np.asarray(value, dtype=np.float32)
            if pts.shape == (5, 2) and np.isfinite(pts).all():
                return pts
    raise ValueError("Target face has no valid five-point landmarks")


def _dtype(node):
    if node.type == "tensor(float16)":
        return np.float16
    if node.type == "tensor(float)":
        return np.float32
    raise ValueError("Unsupported ONNX input type: " + str(node.type))


class ExtraFaceSwapper:
    """Expose the same get(img, target_face, source_face) interface as INSwapper."""

    def __init__(self, path, providers, session=None):
        self.family = model_family(path)
        if self.family == "InsightFace":
            raise ValueError("Not a ReSwapper or HyperSwap model")
        self.model_file = path
        if session is None:
            import onnxruntime as ort
            available = ort.get_available_providers()
            requested = list(providers)
            if requested and requested[0] not in available:
                raise RuntimeError("ONNX provider unavailable: " + requested[0])
            session = ort.InferenceSession(path, providers=requested)
        self.session = session
        self.providers = session.get_providers()
        if providers and providers[0] not in self.providers:
            raise RuntimeError("ONNX failed to initialize requested provider: " + providers[0])
        inputs = session.get_inputs()
        images = [item for item in inputs if len(item.shape) == 4]
        identities = [item for item in inputs if len(item.shape) == 2]
        if len(inputs) != 2 or len(images) != 1 or len(identities) != 1:
            raise ValueError("Expected image and 512-dimensional identity inputs")
        self.image_input, self.identity_input = images[0], identities[0]
        shape = self.image_input.shape
        self.size = shape[2]
        if self.size not in (128, 256) or shape[3] != self.size or shape[1] != 3:
            raise ValueError("Unsupported face crop shape: " + str(shape))
        if self.family == "HyperSwap" and self.size != 256:
            raise ValueError("Expected a 256x256 HyperSwap model")
        if self.identity_input.shape[-1] != 512:
            raise ValueError("Unsupported identity input shape: " + str(self.identity_input.shape))
        self.input_size = (self.size, self.size)
        self.image_dtype = _dtype(self.image_input)
        self.identity_dtype = _dtype(self.identity_input)
        self.emap = None
        if self.family == "ReSwapper":
            import onnx
            from onnx import numpy_helper
            graph = onnx.load(path, load_external_data=False)
            try:
                # The public ReSwapper exports use the final initializer
                # as their identity projection, like the reference InSwapper.
                if not graph.graph.initializer:
                    raise ValueError("ReSwapper identity projection not found")
                matrix = numpy_helper.to_array(graph.graph.initializer[-1])
                if matrix.shape != (512, 512) or not np.isfinite(matrix).all():
                    raise ValueError("Unexpected ReSwapper identity projection")
                self.emap = np.array(matrix, dtype=np.float32, copy=True)
            finally:
                del graph

    def _align(self, image, target):
        pts = _landmarks(target)
        if self.family == "HyperSwap":
            template = _FFHQ
            interpolation = cv2.INTER_CUBIC
            border = cv2.BORDER_REFLECT
        else:
            ratio = self.size / 128.0
            template = _ARCFACE * ratio
            template[:, 0] += 8.0 * ratio
            interpolation = cv2.INTER_LINEAR
            border = cv2.BORDER_CONSTANT
        matrix, _ = cv2.estimateAffinePartial2D(pts, template)
        if matrix is None or not np.isfinite(matrix).all():
            raise ValueError("Could not align target face")
        crop = cv2.warpAffine(image, matrix, self.input_size,
                              flags=interpolation, borderMode=border)
        return crop, matrix

    def _paste(self, image, crop, matrix):
        height, width = image.shape[:2]
        if self.family == "HyperSwap":
            mask = np.zeros((self.size, self.size), np.float32)
            cv2.ellipse(mask, (self.size // 2, self.size // 2),
                        (int(self.size * .35), int(self.size * .4)),
                        0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (15, 15), 0)
            interp = cv2.INTER_LANCZOS4
        else:
            # Standard soft crop mask; leave central facial texture untouched.
            mask = np.ones((self.size, self.size), np.float32)
            edge = max(self.size // 20, 2)
            mask[:edge, :] = mask[-edge:, :] = 0
            mask[:, :edge] = mask[:, -edge:] = 0
            mask = cv2.GaussianBlur(mask, (2 * edge + 1, 2 * edge + 1), 0)
            interp = cv2.INTER_LINEAR
        inv = cv2.invertAffineTransform(matrix)
        warp = cv2.warpAffine(crop, inv, (width, height), flags=interp,
                              borderMode=cv2.BORDER_CONSTANT)
        alpha = cv2.warpAffine(mask, inv, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)
        alpha = np.clip(alpha, 0, 1)[..., None]
        mixed = image.astype(np.float32) * (1.0 - alpha) + warp.astype(np.float32) * alpha
        return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)

    def get(self, img, target_face, source_face, paste_back=True):
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("Expected an 8-bit BGR image")
        aligned, matrix = self._align(img, target_face)
        rgb = aligned[..., ::-1].astype(np.float32) / 255.0
        latent = _embedding(source_face)
        if self.family == "HyperSwap":
            rgb = rgb * 2.0 - 1.0
        else:
            latent = latent @ self.emap
            norm = float(np.linalg.norm(latent))
            if not np.isfinite(norm) or norm <= 1e-8:
                raise ValueError("Invalid projected identity embedding")
            latent /= norm
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None],
                                    dtype=self.image_dtype)
        prediction = self.session.run(None, {
            self.image_input.name: blob,
            self.identity_input.name: np.ascontiguousarray(latent, dtype=self.identity_dtype),
        })[0]
        if prediction.shape != (1, 3, self.size, self.size):
            raise ValueError("Unexpected ONNX output shape: " + str(prediction.shape))
        if not np.isfinite(prediction).all():
            raise ValueError("Face swap returned invalid pixels")
        rgb_out = prediction[0].transpose(1, 2, 0).astype(np.float32)
        if self.family == "HyperSwap":
            rgb_out = (rgb_out + 1.0) * 0.5
        bgr = np.ascontiguousarray(np.clip(np.rint(rgb_out[..., ::-1] * 255), 0, 255).astype(np.uint8))
        if not paste_back:
            return bgr, matrix
        return self._paste(img, bgr, matrix)
