import hashlib
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import backend.rag.pdf_assets as pdf_assets_module
from backend.rag.pdf_assets import (
	PdfAssetError,
	PdfChunkPageSource,
	PdfImageAsset,
	PdfPageRenderError,
	UnknownPdfImageIdError,
	_extracted_image_asset_id,
	_page_asset_id,
	_parse_extracted_image_id,
	build_pdf_visual_asset,
)


def _source(chunk_id: str = "a" * 64) -> PdfChunkPageSource:
	return PdfChunkPageSource(
		chunk_id=chunk_id,
		document_id="b" * 64,
		document_name="Patient Guide",
		filename="patient-guide.pdf",
		page_start=4,
		page_end=4,
		page_number=4,
		chunk_content="content",
		source_path=Path("patient-guide.pdf"),
	)


def test_pdf_asset_id_helpers_validate_and_round_trip() -> None:
	chunk_id = "a" * 64
	image_id = _extracted_image_asset_id(chunk_id, 17)

	assert _page_asset_id(chunk_id) == f"pdfpage_{chunk_id}"
	assert image_id == f"pdfimg_{chunk_id}_17"
	assert _parse_extracted_image_id(image_id) == (chunk_id, 17)

	with pytest.raises(PdfAssetError, match="64-character lowercase hex"):
		_page_asset_id("A" * 64)
	with pytest.raises(PdfAssetError, match="non-negative"):
		_extracted_image_asset_id(chunk_id, -1)
	with pytest.raises(UnknownPdfImageIdError, match="Invalid extracted"):
		_parse_extracted_image_id(f"pdfpage_{chunk_id}")


def test_build_pdf_visual_asset_converts_unsupported_image_to_png() -> None:
	pil_image = Image.new("RGB", (2, 1), (255, 0, 0))
	try:
		output = BytesIO()
		pil_image.save(output, format="BMP")
		bmp_bytes = output.getvalue()
	finally:
		pil_image.close()

	image = PdfImageAsset(
		image_id="pdfimg_" + "a" * 64 + "_0",
		source=_source(),
		image_index=0,
		name="diagram.bmp",
		mime_type="image/bmp",
		data=bmp_bytes,
		width=2,
		height=1,
	)

	asset = build_pdf_visual_asset(image)

	assert asset.asset_id == image.image_id
	assert asset.asset_kind == "extracted_image"
	assert asset.image.mime_type == "image/png"
	assert asset.image.name == "diagram.png"
	assert asset.image.data.startswith(b"\x89PNG\r\n\x1a\n")
	assert asset.data_url.startswith("data:image/png;base64,")
	assert asset.data_hash == hashlib.sha3_256(asset.image.data).hexdigest()
	assert asset.data_url_hash == hashlib.sha3_256(
		asset.data_url.encode("utf-8")
	).hexdigest()


def test_render_pdf_page_to_png_preserves_fractional_scale(monkeypatch) -> None:
	scales = []
	source_path = Path("source.pdf")

	class FakeBitmap:
		def to_pil(self):
			return Image.new("RGB", (2, 1), (0, 255, 0))

		def close(self):
			pass

	class FakePage:
		def render(self, **kwargs):
			scales.append(kwargs["scale"])
			return FakeBitmap()

		def close(self):
			pass

	class FakePdfDocument:
		def __init__(self, _path):
			pass

		def __getitem__(self, _index):
			return FakePage()

		def close(self):
			pass

	monkeypatch.setitem(
		sys.modules,
		"pypdfium2",
		SimpleNamespace(PdfDocument=FakePdfDocument),
	)

	png_bytes, width, height = pdf_assets_module._render_pdf_page_to_png(
		source_path,
		1,
		0.5,
	)

	assert scales == [0.5]
	assert width == 2
	assert height == 1
	assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("scale", [True, 0, -1, float("nan"), float("inf")])
def test_clean_render_scale_rejects_invalid_values(scale) -> None:
	with pytest.raises(PdfPageRenderError, match="positive number"):
		pdf_assets_module._clean_render_scale(scale)  # noqa: SLF001
