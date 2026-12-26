"""data/ मधील प्रत्येक PDF मधून मराठी text नीट निघतोय का ते तपासतो.
निकाल check_output.txt मध्ये लिहितो (VS Code मध्ये उघडून बघ)."""
from pathlib import Path

from pypdf import PdfReader


def devanagari_ratio(text):
    """अक्षरांपैकी देवनागरी अक्षरांचं प्रमाण (0 ते 1)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    deva = [c for c in letters if "\u0900" <= c <= "\u097f"]
    return len(deva) / len(letters)


lines = []
for path in sorted(Path("data").glob("*.pdf")):
    reader = PdfReader(path)
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    ratio = devanagari_ratio(text)

    if len(text.strip()) < 200:
        verdict = "वाईट: text जवळजवळ नाही (scanned PDF असू शकते)"
    elif ratio < 0.5:
        verdict = "संशयास्पद: देवनागरी कमी आहे (जुना font किंवा English PDF असू शकते)"
    else:
        verdict = "ठीक"

    lines.append(f"{path.name}: pages={len(reader.pages)}, अक्षरं={len(text)}, "
                 f"देवनागरी={ratio:.0%} -> {verdict}")
    lines.append("   सुरुवात: " + text.strip()[:200].replace("\n", " "))
    lines.append("")

if not lines:
    lines.append("data/ मध्ये एकही PDF सापडली नाही.")

Path("check_output.txt").write_text("\n".join(lines), encoding="utf-8")
print("तयार. check_output.txt उघडून बघ.")