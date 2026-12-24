# First, so MinerU's environment is set before MinerU is imported.
from app import cli  # isort: skip

import torch

from app.lines import build_lines, model_confidence
from app.model_scores import ModelLine, _Recorder, line_confidences, model_lines
from app.scores import OcrScore


def text_block(text, box=(0.1, 0.2, 0.5, 0.4)):
    return {"type": "text", "bbox": list(box), "content": text}


def test_each_line_gets_the_mean_probability_of_its_tokens():
    tokens = ["নাম", ": ক", "\n", "Name", ": A", "\n"]
    probabilities = [0.9, 0.7, 1.0, 0.99, 0.97, 1.0]

    assert line_confidences(tokens, probabilities) == [80.0, 98.0, 0.0]


def test_a_token_that_ends_a_line_counts_for_that_line():
    assert line_confidences(["নাম", ": ক\n", "B"], [0.9, 0.5, 0.6]) == [70.0, 60.0]


def test_empty_lines_of_the_answer_are_left_out():
    found = model_lines("নাম: ক\n\nName: A", ["নাম: ক", "\n", "\n", "Name: A"], [0.8, 1, 1, 0.9])

    assert found == [ModelLine("নাম: ক", 80.0), ModelLine("Name: A", 90.0)]


def test_the_recorder_keeps_the_chosen_token_of_every_row_until_it_stops():
    recorder = _Recorder()
    step1 = torch.log(torch.tensor([[0.1, 0.8, 0.1], [0.6, 0.2, 0.2]]))
    step2 = torch.log(torch.tensor([[0.5, 0.4, 0.1], [0.1, 0.1, 0.8]]))
    step3 = torch.log(torch.tensor([[0.1, 0.2, 0.7], [0.3, 0.6, 0.1]]))

    for scores in (step1, step2, step3):
        assert recorder(None, scores) is scores

    rows = recorder.rows(2, stop_ids={2})
    assert [t for t, _ in rows[0]] == [1, 0]
    assert [round(p, 2) for _, p in rows[0]] == [0.8, 0.5]
    # The second row stopped at its second step; what came after was padding.
    assert [t for t, _ in rows[1]] == [0]


def test_a_bangla_line_the_ocr_misread_takes_the_language_models_score():
    misread = OcrScore(0.1, 0.2, 0.5, 0.3, 0.63, ":四可同")
    written = [ModelLine("নাম: শিরিন আক্তার", 93.4)]

    assert build_lines([text_block("নাম: শিরিন আক্তার")], 100, 100, [misread], written)[0].confidence == 93.4


def test_the_ocr_score_comes_first_where_it_read_the_same_text():
    read = OcrScore(0.1, 0.2, 0.5, 0.3, 0.98, "Name: MD. ZAKIR HOSSAIN")
    written = [ModelLine("Name: MD. ZAKIR HOSSAIN", 99.9)]

    assert build_lines([text_block("Name: MD. ZAKIR HOSSAIN")], 100, 100, [read], written)[0].confidence == 98.0


def test_tidied_text_still_finds_its_line_but_other_text_does_not():
    written = [ModelLine("**নাম:** মোঃ জাকির হোসেন", 91.0), ModelLine("পিতা: আঃ রশিদ মাদবর", 88.0)]

    assert model_confidence("নাম: মোঃ জাকির হোসেন", written) == 91.0
    assert model_confidence("মাতা: জুলেখা বেগম", written) is None


def test_without_recorded_scores_a_bangla_line_has_none():
    assert build_lines([text_block("শিরিন আক্তার")], 100, 100)[0].confidence is None
