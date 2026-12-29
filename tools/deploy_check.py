"""배포 환경 점검: 글자를 그린 가짜 라벨을 한국·미국 설정으로 읽고 엔진과 메모리를 출력한다."""
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from core.ocr import run_ocr  # noqa: E402

font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 64)
img = Image.new("RGB", (3024, 4032), "white")
d = ImageDraw.Draw(img)
for i in range(36):
    d.text((120, 80 + i * 108), "원재료명: 밀가루, 설탕, 우유, 대두 함유 Contains: Milk, Soy, Wheat", font=font, fill="black")

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
assert not at.exception, at.exception
for langs, word in ((("ko", "en"), "우유"), (("en",), "Milk"), (("ko", "en"), "대두")):
    t = time.time()
    r = run_ocr(img, langs)
    mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(langs, r.engine, len(r.lines), "lines", f"{time.time() - t:.1f}s", f"peak {mb}MB", r.error or "", flush=True)
    assert r.engine == "PaddleOCR", "PaddleOCR가 아닌 엔진으로 넘어감"
    assert any(word in l.text for l in r.lines), word
