"""Fields of the e-TIN certificate, bank cheques and statements, and income documents. All values are invented."""

from __future__ import annotations

from nidverify import document_checks, document_parser
from nidverify.document_parser import BANK, ETIN, INCOME
from nidverify.models import ChosenField, OcrLine, OcrPass


def ocr(*texts: str, confidence: float | None = 90.0) -> OcrPass:
    return OcrPass("page", [OcrLine(t, confidence, 0, 30 * i, 100, 20) for i, t in enumerate(texts)])


def values(document, *passes: OcrPass) -> dict[str, str | None]:
    return {f.key: f.value for f in document_parser.parse(document, list(passes))}


def valid(document, *passes: OcrPass) -> dict[str, bool]:
    return {f.key: f.valid for f in document_parser.parse(document, list(passes))}


ETIN_PAGE = ocr(
    "Government of the People's Republic of Bangladesh",
    "National Board of Revenue",
    "Taxpayer's Identification Number (TIN) Certificate",
    "TIN : 123456789012",
    "This is to Certify that SAMPLE PERSON KHAN is a Registered Taxpayer of National Board of Revenue under the",
    "jurisdiction of Taxes Circle-150 (Salaries) Taxes Zone 07, Dhaka.",
    "Taxpayer's Particulars :",
    "1) Name : SAMPLE PERSON KHAN",
    "2) Father's Name : EXAMPLE FATHER KHAN",
    "3) Mother's Name : EXAMPLE MOTHER BEGUM",
    "4) Current Address : House 1, Road 2, Block X,",
    "Testpur, Dhaka-1200",
    "5) Permanent Address : Village Demo, Post Office Demo,",
    "Upazila Demo, District Demo",
    "6) Previous TIN : 987654321",
    "7) Status : Individual -> Bangladeshi Resident",
    "Date : January 12, 2023",
)


def test_etin_certificate_fields():
    got = values(ETIN, ETIN_PAGE)
    assert got["tinNumber"] == "123456789012"
    assert got["name"] == "SAMPLE PERSON KHAN"
    assert got["fatherName"] == "EXAMPLE FATHER KHAN"
    assert got["motherName"] == "EXAMPLE MOTHER BEGUM"
    assert got["currentAddress"] == "House 1, Road 2, Block X, Testpur, Dhaka-1200"
    assert got["permanentAddress"] == "Village Demo, Post Office Demo, Upazila Demo, District Demo"
    assert got["taxesCircle"] == "150 (Salaries)"
    assert got["taxesZone"] == "07, Dhaka"
    assert got["status"] == "Individual -> Bangladeshi Resident"
    assert got["issueDate"] == "2023-01-12"
    found = document_parser.recognized(ETIN, [ETIN_PAGE])
    assert {"taxpayer's identification number", "national board of revenue", "registered taxpayer"} <= set(found)


def test_etin_tin_without_a_label_is_found_and_the_previous_tin_is_not_taken():
    page = ocr("e-TIN Certificate", "Previous TIN : 987654321098", "Your TIN is 1234 5678 9012", "Name SAMPLE PERSON")
    got = values(ETIN, page)
    assert got["tinNumber"] == "123456789012"
    assert got["name"] == "SAMPLE PERSON"


def test_a_short_tin_is_kept_but_marked_for_checking():
    got, ok = values(ETIN, ocr("TIN: 12345678901")), valid(ETIN, ocr("TIN: 12345678901"))
    assert got["tinNumber"] == "12345678901"
    assert ok["tinNumber"] is False


def test_markdown_from_a_vision_language_model_is_read():
    page = ocr("# **TIN Certificate**", "| Field | Value |", "|---|---|", "| TIN | 123456789012 |",
               "| Name | SAMPLE PERSON |", confidence=None)
    got = values(ETIN, page)
    assert got["tinNumber"] == "123456789012"
    assert got["name"] == "SAMPLE PERSON"


CHEQUE_PAGE = ocr(
    "Example Commercial Bank PLC",
    "Testpur Branch, Dhaka",
    "Pay ______________________________ or bearer",
    "Taka ____________________________",
    "A/C Name: SAMPLE PERSON KHAN",
    "A/C No: 1234-5678-90123",
    "Signature",
    "⑈1234567⑈ 123456789⑆ 1234567890123⑈ 10",
)


def test_cheque_fields_with_the_micr_line():
    got = values(BANK, CHEQUE_PAGE)
    assert got["documentKind"] == "Cheque"
    assert got["bankName"] == "Example Commercial Bank PLC"
    assert got["branch"] == "Testpur"
    assert got["accountName"] == "SAMPLE PERSON KHAN"
    assert got["accountNumber"] == "1234567890123"
    assert got["routingNumber"] == "123456789"
    assert got["chequeNumber"] == "1234567"
    assert got["statementPeriod"] is None


STATEMENT_PAGE = ocr(
    "Bank Asia PLC",
    "Statement of Account",
    "Account Name : SAMPLE PERSON KHAN     Account No : 01234567890",
    "Branch : Testpur",
    "Customer Address : House 1, Road 2, Dhaka",
    "Statement Period : 01/01/2024 to 30/06/2024",
    "Currency : BDT",
    "Opening Balance 50,000.00",
    "05/01/2024 Cash deposit 20,000.00 70,000.00",
    "Closing Balance : 1,25,000.50",
)


def test_bank_statement_fields():
    got = values(BANK, STATEMENT_PAGE)
    assert got["documentKind"] == "Bank statement"
    assert got["bankName"] == "Bank Asia PLC"
    assert got["accountName"] == "SAMPLE PERSON KHAN"
    assert got["accountNumber"] == "01234567890"
    assert got["branch"] == "Testpur"
    assert got["statementPeriod"] == "2024-01-01 to 2024-06-30"
    assert got["openingBalance"] == "50,000.00"
    assert got["closingBalance"] == "125,000.50"
    assert got["currency"] == "BDT"
    # A statement has no MICR line, even when a row holds many digits.
    assert got["routingNumber"] is None


SALARY_PAGE = ocr(
    "Example Textiles Limited",
    "SALARY CERTIFICATE",
    "This is to certify that Mr. SAMPLE PERSON KHAN, son of EXAMPLE FATHER KHAN, is working in our company as",
    "Senior Officer since 2019.",
    "Designation : Senior Officer",
    "TIN : 123456789012",
    "Basic Salary : 40,000.00",
    "House Rent : 20,000.00",
    "Gross Salary : Tk. 85,000/- per month",
    "Date : 15/03/2024",
)


def test_salary_certificate_fields():
    got = values(INCOME, SALARY_PAGE)
    assert got["documentKind"] == "Salary certificate"
    assert got["name"] == "SAMPLE PERSON KHAN"
    assert got["organization"] == "Example Textiles Limited"
    assert got["designation"] == "Senior Officer"
    assert got["tinNumber"] == "123456789012"
    assert got["monthlyIncome"] == "85,000.00"
    assert got["issueDate"] == "2024-03-15"


def test_tax_return_acknowledgement():
    page = ocr(
        "Acknowledgement Receipt of Return of Income",
        "Assessment Year : 2024-2025",
        "Name of the Assessee : SAMPLE PERSON KHAN",
        "TIN : 123456789012",
        "Total Income : 12,50,000",
    )
    got = values(INCOME, page)
    assert got["documentKind"] == "Income tax return"
    assert got["name"] == "SAMPLE PERSON KHAN"
    assert got["period"] == "2024-25"
    assert got["annualIncome"] == "1,250,000.00"


def test_a_later_pass_fills_what_the_first_missed():
    first = ocr("TIN Certificate", "TIN : 12345", confidence=60.0)
    second = ocr("TIN : 123456789012", "Name : SAMPLE PERSON")
    got = values(ETIN, first, second)
    assert got["tinNumber"] == "123456789012"
    assert got["name"] == "SAMPLE PERSON"


def test_values_of_other_types():
    assert document_parser.amount_of("Tk 1,20,000/-") == "120,000.00"
    assert document_parser.amount_of("12/03/2024") is None
    assert document_parser.amount_of("Grade 12") is None
    assert document_parser.date_of("5th March 2024") == "2024-03-05"
    assert document_parser.date_of("৩১/১২/২০২৩") == "2023-12-31"


# ---------------------------------------------------------------- checks


def chosen(**fields: str) -> list[ChosenField]:
    return [ChosenField(k, k, v, "Engine", "why") for k, v in fields.items()]


def test_etin_read_needs_a_12_digit_tin_and_an_etin_page():
    assert document_checks.document_read(ETIN, True, chosen(tinNumber="123456789012"), ["e-tin"]).status == "pass"
    assert document_checks.document_read(ETIN, True, chosen(tinNumber="123456789012"), []).status == "review"
    assert document_checks.document_read(ETIN, True, chosen(name="X"), ["e-tin"]).detail == "The 12-digit TIN was not read"
    assert document_checks.document_read(ETIN, False, [], []).status == "review"


def test_bank_and_income_read():
    bank = chosen(documentKind="Cheque", accountNumber="1234567890123", bankName="Example Bank")
    assert document_checks.document_read(BANK, True, bank, ["bank"]).detail == (
        "Cheque: account 1234567890123, Example Bank"
    )
    income = chosen(documentKind="Pay slip", monthlyIncome="50,000.00")
    assert document_checks.document_read(INCOME, True, income, ["payslip"]).detail == "Pay slip: 50,000.00 a month"
    assert document_checks.document_read(INCOME, True, chosen(documentKind="Pension"), []).status == "review"


def test_name_match_with_the_nid():
    nid = {"nameEn": "MD. SAMPLE PERSON KHAN", "nameBn": "মোঃ নমুনা ব্যক্তি"}
    same = document_checks.name_match(ETIN, chosen(name="MOHAMMAD SAMPLE PERSON KHAN"), nid)
    assert same.status == "pass"
    close = document_checks.name_match(ETIN, chosen(name="SAMPLE PERSN KHAN"), nid)
    assert close.status == "review"
    other = document_checks.name_match(ETIN, chosen(name="ANOTHER HUMAN BEING"), nid)
    assert other.status == "fail"
    bangla = document_checks.name_match(ETIN, chosen(name="মোহাম্মদ নমুনা ব্যক্তি"), nid)
    assert bangla.status == "pass"
    assert document_checks.name_match(ETIN, chosen(name="SAMPLE PERSON"), {}).status == "pending"
    assert document_checks.name_match(ETIN, chosen(), nid).status == "pending"
