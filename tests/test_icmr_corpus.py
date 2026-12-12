from scripts.expand_icmr_corpus import infer_year, parse_listing, title_key


def test_listing_parser_keeps_official_pdf_provenance_and_specialty():
    html = """
    <h2>STWs Volume I</h2>
    <div class="card-header"><a class="btn">Cardiology</a></div>
    <table><tbody><tr>
      <td>1</td><td>Atrial Fibrillation</td>
      <td><a href="/icmrobject/uploads/STWs/atrial-fibrillation.pdf">PDF</a></td>
    </tr></tbody></table>
    <table><tbody><tr>
      <td>2</td><td>External PDF</td>
      <td><a href="https://example.com/unsafe.pdf">PDF</a></td>
    </tr></tbody></table>
    """

    records = parse_listing(html, "https://www.icmr.gov.in/standard-treatment-workflows-stws")

    assert records == [{
        "title": "Atrial Fibrillation",
        "specialty": "Cardiology",
        "url": "https://www.icmr.gov.in/icmrobject/uploads/STWs/atrial-fibrillation.pdf",
    }]
    assert title_key("Acute Kidney Injury (AKI)") == "acute kidney injury"
    assert infer_year("ICMR treatment guidelines 2019, 2nd edition") == 2019
