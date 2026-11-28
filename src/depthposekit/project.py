"""The anatomical schema shared by annotation, training, and inference."""

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass(frozen=True)
class Project:
    name: str
    animal: str
    keypoints: tuple[str, ...]
    skeleton: tuple[tuple[str, str], ...] = ()
    max_instances: int = 2
    oks_sigmas: tuple[float, ...] = ()

    def __post_init__(self):
        if not self.name.strip() or not self.animal.strip():
            raise ValueError("Give the project and animal class a name.")
        if not self.keypoints or any(not point.strip() for point in self.keypoints):
            raise ValueError("Define at least one named keypoint.")
        if len(set(self.keypoints)) != len(self.keypoints):
            raise ValueError("Keypoint names must be unique.")
        if not isinstance(self.max_instances, int) or not 1 <= self.max_instances <= 32:
            raise ValueError("Choose between 1 and 32 animals per image.")
        for a, b in self.skeleton:
            if a == b or a not in self.keypoints or b not in self.keypoints:
                raise ValueError(f"Invalid skeleton edge: {a} — {b}")
        if self.oks_sigmas and (len(self.oks_sigmas) != len(self.keypoints)
                or any(not math.isfinite(x) or x <= 0 for x in self.oks_sigmas)):
            raise ValueError("Provide one positive OKS sigma per keypoint.")

    @classmethod
    def from_dict(cls, value):
        return cls(value["name"], value["animal"], tuple(value["keypoints"]),
                   tuple(tuple(edge) for edge in value.get("skeleton", [])), value.get("max_instances", 2),
                   tuple(float(x) for x in value.get("oks_sigmas", [])))

    @property
    def sigmas(self):
        return self.oks_sigmas or (0.10,) * len(self.keypoints)

    @classmethod
    def read(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def metadata(self):
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))


MOUSE = Project(
    "Top-view mice", "mouse", ("nose", "ear_1", "ear_2", "neck", "hip_1", "hip_2", "tail_base"),
    (("nose", "neck"), ("ear_1", "neck"), ("ear_2", "neck"), ("neck", "hip_1"), ("neck", "hip_2"),
     ("hip_1", "tail_base"), ("hip_2", "tail_base")),
)


def write_json(path, data):
    """Write a complete file so an interrupted save keeps the earlier annotations."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
