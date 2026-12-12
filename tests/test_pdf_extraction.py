import pymupdf

from src.ingestion.extract import extract_pdf


def test_pdf_extraction_records_py_mupdf_table_rows_and_metadata(tmp_path):
    pdf_path = tmp_path / "clinical.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.draw_line((50, 50), (300, 50))
    page.draw_line((50, 80), (300, 80))
    page.draw_line((50, 110), (300, 110))
    page.draw_line((50, 140), (300, 140))
    page.draw_line((50, 50), (50, 140))
    page.draw_line((175, 50), (175, 140))
    page.draw_line((300, 50), (300, 140))
    page.insert_text((60, 70), "Investigation")
    page.insert_text((185, 70), "Purpose")
    page.insert_text((60, 100), "Procalcitonin")
    page.insert_text((185, 100), "Bacterial infection")
    page.insert_text((60, 130), "Blood culture")
    page.insert_text((185, 130), "Suspected sepsis")
    document.save(pdf_path)
    document.close()

    extracted = extract_pdf(
        pdf_path,
        tmp_path / "processed",
        document_metadata={
            "title": "Official clinical guideline",
            "source_url": "https://www.icmr.gov.in/clinical.pdf",
        },
    )

    assert extracted["metadata"]["source_url"] == "https://www.icmr.gov.in/clinical.pdf"
    assert len(extracted["pages"]) == 1
    assert extracted["pages"][0]["tables"][0]["rows"][1][0] == "Procalcitonin"
