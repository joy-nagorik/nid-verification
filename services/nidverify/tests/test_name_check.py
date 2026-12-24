"""The English / Bangla name cross-check. All names are common Bangladeshi names written for the tests."""

import pytest

from nidverify.name_check import cross_check

MATCH = [
    ("MD. ARIFUL ISLAM", "মোঃ আরিফুল ইসলাম"),
    ("MOHAMMAD ARIFUL ISLAM", "মোঃ আরিফুল ইসলাম"),
    ("MD. ZAKIR HOSSAIN", "মোঃ জাকির হোসেন"),
    ("MD JAKIR HOSEN", "মোহাম্মদ জাকির হোসেন"),
    ("JOYNAL MIA", "জয়নাল মিয়া"),
    ("MST. FATEMA KHATUN", "মোছাঃ ফাতেমা খাতুন"),
    ("MOSAMMAT FATIMA KHATUN", "মোসাঃ ফাতেমা খাতুন"),
    ("NASRIN AKTER", "নাসরিন আক্তার"),
    ("NASREEN AKHTAR", "নাসরীন আখতার"),
    ("A. RAHIM MIAH", "আঃ রহিম মিয়া"),
    ("ABDUR RAHIM MIA", "আঃ রহিম মিয়া"),
    ("ABDUL KARIM", "আব্দুল করিম"),
    ("MD. JASIM UDDIN", "মোঃ জসিম উদ্দিন"),
    ("MD. JASIMUDDIN", "মোঃ জসিম উদ্দিন"),
    ("MIZANUR RAHMAN", "মিজানুর রহমান"),
    ("SAMAPTI RANI DAS", "সমাপ্তি রানী দাস"),
    ("SOMAPTI BISWAS", "সমাপ্তি বিশ্বাস"),
    ("RASHIDA BEGUM", "রাশিদা বেগম"),
    ("ABUL KALAM AZAD", "আবুল কালাম আজাদ"),
    ("S. M. SHAHIDUL HAQUE", "এস, এম, শহিদুল হক"),
    ("SM SHAHIDUL HOQUE", "এস. এম. শহীদুল হক"),
    ("A.K.M. NURUZZAMAN", "এ.কে.এম. নুরুজ্জামান"),
    ("SHAHJAHAN CHOWDHURY", "শাহজাহান চৌধুরী"),
    ("KAZI NAZRUL ISLAM", "কাজী নজরুল ইসলাম"),
    ("SYED MAHBUBUR RAHMAN", "সৈয়দ মাহবুবুর রহমান"),
    ("MD. ABDULLAH AL MAMUN", "মোঃ আব্দুল্লাহ আল মামুন"),
    ("SHEIKH FARID AHMED", "শেখ ফরিদ আহমেদ"),
    ("SK. FARID AHMMED", "শেখ ফরিদ আহাম্মদ"),
    ("KRISHNA CHANDRA ROY", "কৃষ্ণ চন্দ্র রায়"),
    ("LAXMI RANI SARKER", "লক্ষ্মী রানী সরকার"),
    ("JAHANGIR ALAM", "জাহাঙ্গীর আলম"),
    ("MD. SIDDIQUR RAHMAN", "মোঃ ছিদ্দিকুর রহমান"),
    ("ANWAR HOSSAIN BHUIYAN", "আনোয়ার হোসেন ভূঁইয়া"),
    ("PARVIN SULTANA", "পারভীন সুলতানা"),
    ("TASLIMA NASRIN", "তসলিমা নাসরিন"),
    ("MD. RUHUL AMIN", "মোঃ রুহুল আমিন"),
    ("SUMAIYA AKTER", "সুমাইয়া আক্তার"),
    ("MOST. AYESHA SIDDIKA", "মোছাঃ আয়েশা সিদ্দিকা"),
    ("BISHWAJIT KUMAR SAHA", "বিশ্বজিৎ কুমার সাহা"),
    ("MD. YOUSUF ALI", "মোঃ ইউসুফ আলী"),
    ("SANDHYA RANI", "সন্ধ্যা রানী"),
    ("MD. SHAMSUL HOQUE TALUKDER", "মোঃ শামসুল হক তালুকদার"),
    ("UMME KULSUM", "উম্মে কুলসুম"),
    ("MD. RAFIQUL ISLAM", "মোঃ রফিকুল ইসলাম"),
    ("HRIDOY AHAMED", "হৃদয় আহমেদ"),
    ("MD. MOSTAFIZUR RAHMAN", "মোঃ মোস্তাফিজুর রহমান"),
    ("NUR MOHAMMAD", "নুর মোহাম্মদ"),
    ("MD. SAIFUL ISLAM", "মো: সাইফুল ইসলাম"),
 ("MD. ABDUS SALAM","মোঃ আব্দুস ছালাম"),("TANVIR AHMED","তানভীর আহমেদ"),("MOST. SHEULY BEGUM","মোছাঃ শিউলী বেগম"),
 ("MD. DELOWAR HOSSAIN","মোঃ দেলোয়ার হোসেন"),("MD. SHAHIN ALAM","মোঃ শাহিন আলম"),("MAHFUZA KHANAM","মাহফুজা খানম"),
 ("MD. MOHIUDDIN","মোঃ মহিউদ্দিন"),("GOLAM MOSTAFA","গোলাম মোস্তফা"),("MD. ABU BAKKAR SIDDIQUE","মোঃ আবু বক্কর সিদ্দিক"),
 ("SREE NARAYAN CHANDRA DAS","শ্রী নারায়ন চন্দ্র দাস"),("MD. EMDADUL HAQUE","মোঃ এমদাদুল হক"),("MD. OBAIDUL ISLAM","মোঃ ওবায়দুল ইসলাম"),
 ("ROKEYA BEGUM","রোকেয়া বেগম"),("WAHIDUZZAMAN","ওয়াহিদুজ্জামান"),("JEWEL RANA","জুয়েল রানা"),("MST. JHARNA KHATUN","মোছাঃ ঝর্ণা খাতুন"),
 ("DIPAK KUMAR DEY","দীপক কুমার দে"),("PROSENJIT SARKAR","প্রসেনজিৎ সরকার"),("MD. ASHRAFUL ALAM","মোঃ আশরাফুল আলম"),
 ("NAZMUN NAHAR","নাজমুন নাহার"),("MD. TOFAZZAL HOSSAIN","মোঃ তোফাজ্জল হোসেন"),("QUAZI ANISUR RAHMAN","কাজী আনিসুর রহমান"),
 ("TANIA SULTANA","তানিয়া সুলতানা"),("MD. IBRAHIM KHALIL","মোঃ ইব্রাহিম খলিল"),("UJJAL KUMAR","উজ্জ্বল কুমার"),("SWAPNA RANI","স্বপ্না রানী"),
 ("GIAS UDDIN","গিয়াস উদ্দিন"),("MD. EUSUF ALI","মোঃ ইউসুফ আলী"),("CHAN MIA","চাঁন মিয়া"),("MD. LITON MIA","মোঃ লিটন মিয়া"),
 ("MOHAMMED ALI","মোহাম্মদ আলী"),("HAZERA KHATUN","হাজেরা খাতুন"),("AMBIA KHATUN","আম্বিয়া খাতুন"),("PURNIMA RANI","পূর্ণিমা রানী"),
 ("ZANNATUL FERDOUS","জান্নাতুল ফেরদৌস"),("SHAHANAJ PARVIN","শাহানাজ পারভীন"),("MD. SHAJAHAN ALI","মোঃ শাহজাহান আলী"),
 ("MD. NAZRUL ISLAM","মোঃ নজরুল ইসলাম"),("MD. KAMRUL HASAN","মোঃ কামরুল হাসান"),("MD. ABDUL HANNAN","মোঃ আব্দুল হান্নান"),
 ("SHARMIN AKTER","শারমিন আক্তার"),("MD. MONIRUZZAMAN","মোঃ মনিরুজ্জামান"),("MD. HABIBUR RAHMAN","মোঃ হাবিবুর রহমান"),
 ("SALMA KHATUN","সালমা খাতুন"),("MD. ALAMGIR HOSSAIN","মোঃ আলমগীর হোসেন"),("RUMA AKTER","রুমা আক্তার"),("MD. BABUL MIA","মোঃ বাবুল মিয়া"),
 ("MD. SOHEL RANA","মোঃ সোহেল রানা"),("SUMON CHANDRA DAS","সুমন চন্দ্র দাস"),("MD. MASUD RANA","মোঃ মাসুদ রানা"),
 ("MD. SELIM REZA","মোঃ সেলিম রেজা"),("MD. FARUK AHMED","মোঃ ফারুক আহমেদ"),("KHADIZA BEGUM","খাদিজা বেগম"),("MD. AL AMIN","মোঃ আল আমিন"),
 ("MD. ROBIUL ISLAM","মোঃ রবিউল ইসলাম"),("ROWSHAN ARA","রওশন আরা"),("MD. ANOWAR HOSSAIN","মোঃ আনোয়ার হোসেন"),("NURJAHAN BEGUM","নুরজাহান বেগম"),
 ("MD. SHAFIQUL ISLAM","মোঃ শফিকুল ইসলাম"),("MD. MOKBUL HOSSAIN","মোঃ মকবুল হোসেন"),("LUTFOR RAHMAN","লুৎফর রহমান"),
 ("MD. GOLAM RABBANI","মোঃ গোলাম রব্বানী"),("MD. ABDUL QUDDUS","মোঃ আব্দুল কুদ্দুস"),("ANJUMAN ARA","আঞ্জুমান আরা"),("MD. RIAZ UDDIN","মোঃ রিয়াজ উদ্দিন"),
 ("MD. TARIQUL ISLAM","মোঃ তারিকুল ইসলাম"),("MD. ZAHIDUL ISLAM","মোঃ জাহিদুল ইসলাম"),("HOSNE ARA BEGUM","হোসনে আরা বেগম"),
 ("MD. ABDUL WADUD","মোঃ আব্দুল ওয়াদুদ"),("MD. MAHBUB ALAM","মোঃ মাহবুব আলম"),("SHILPI RANI PAUL","শিল্পী রানী পাল"),
 ("MD. SHAHIDULLAH","মোঃ শহীদুল্লাহ"),("BIJOY KUMAR GHOSH","বিজয় কুমার ঘোষ"),("MD. NASIR UDDIN","মোঃ নাছির উদ্দিন"),("MD. NASER","মোঃ নাসির"),
 ("TAPAN KUMAR DUTTA","তপন কুমার দত্ত"),("MD. ENAMUL HUQ","মোঃ এনামুল হক"),
]
# One letter of the Bangla name misread, as OCR does.
FLAG = [
    ("MD. ARIFUL ISLAM", "মোঃ আবিকুল ইসলাম"),     # র->ব, ফ->ক
    ("SAMAPTI RANI DAS", "সমান্তি রানী দাস"),       # প্ত -> ন্ত
    ("MD. ZAKIR HOSSAIN", "মোঃ জাকির হোমেন"),      # স -> ম
    ("NASRIN AKTER", "নাসরিন আক্কার"),              # ক্ত -> ক্ক
    ("MD. JASIM UDDIN", "মোঃ জসিম উদ্দন"),          # i-kar lost
    ("RASHIDA BEGUM", "রাশিদা বেগস"),               # ম -> স
    ("ABDUL KARIM", "আব্দুল কবিম"),                 # র -> ব
    ("ABEDIN SARKER", "আবেদান সরকার"),           # ী -> া
    ("MD. RUHUL AMIN", "মোঃ রুহুল আসিন"),           # ম -> স
]


@pytest.mark.parametrize(("english", "bangla"), MATCH)
def test_a_name_and_its_usual_spelling_match(english, bangla):
    assert cross_check(english, bangla)[0] == "match"


@pytest.mark.parametrize(("english", "bangla"), FLAG)
def test_a_misread_letter_is_flagged(english, bangla):
    assert cross_check(english, bangla)[0] in ("mismatch", "vowel")


def test_a_missing_name_is_skipped():
    assert cross_check("", "মোঃ রহিম")[0] == "skip"
    assert cross_check("MD. RAHIM", "")[0] == "skip"


def test_an_unknown_abbreviation_is_skipped_not_flagged():
    assert cross_check("KAMAL UDDIN", "কাঃ উদ্দিন")[0] == "skip"


@pytest.mark.parametrize(
    ("english", "bangla"),
    [
        ("MD. JASIM UDDIN", "মোঃ জসিম উদ্দীন"),  # ি read as ী
        ("NASRIN AKTER", "নাসরিন আক্তর"),  # া lost
        ("SHAHIDUL ISLAM", "সহিদুল ইসলাম"),  # শ read as স: one class
        ("MIZANUR RAHMAN", "মিজানর রহমান"),  # ু lost
        ("FATEMA KHATUN", "ফাতেমা খাতন"),  # ু lost
    ],
)
def test_what_the_check_cannot_see_still_matches(english, bangla):
    """The limits, pinned so nobody relies on the check for these."""
    assert cross_check(english, bangla)[0] == "match"


@pytest.mark.parametrize(("english", "bangla"), [("TANVI", "তন্বী"), ("MD. YOUSEF", "মোঃ ইউসুফ")])
def test_known_false_alarms(english, bangla):
    """Right names that the check flags; the reason it only asks for a check and never rejects."""
    assert cross_check(english, bangla)[0] != "match"
