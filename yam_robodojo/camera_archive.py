"""Save synchronized RGB evidence without changing policy inputs."""
from io import BytesIO
from zipfile import ZipFile

from PIL import Image


class CameraArchive:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.archive = ZipFile(self.path, "x")
        return self

    def __exit__(self, *exc):
        self.archive.close()

    def capture(self, obs, step):
        image = Image.new("RGB", (640, 1080))
        for i, name in enumerate(("topdown_left", "wrist_left_left", "wrist_right_left")):
            image.paste(Image.fromarray(obs["images"][name]), (0, 360 * i))
        buf = BytesIO()
        image.save(buf, "JPEG", quality=93, subsampling=0)
        self.archive.writestr(f"{step:06d}.jpg", buf.getvalue())
