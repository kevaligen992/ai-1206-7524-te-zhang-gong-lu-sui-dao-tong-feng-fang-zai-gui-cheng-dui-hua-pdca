"""Unit tests for jetfan_dialog_lexer multi-turn cleaning, offset fidelity, and coreference."""

import unittest

from tunnel_vent_rag.jetfan_dialog_lexer import (
    DialogContext,
    JetfanDialogLexerService,
)


class TestJetfanDialogLexer(unittest.TestCase):
    def setUp(self) -> None:
        self.lexer = JetfanDialogLexerService()

    def test_bom_zero_width_emoji_and_nfkc_offset_fidelity(self) -> None:
        raw = "\ufeff左线Ｋ１２＋５００\u200b　ＪＦ－Ｎ０４起火🔥，怎么控烟？"
        lexed, _ = self.lexer.lex_turn(raw)

        self.assertNotIn("\ufeff", lexed.cleaned_text)
        self.assertNotIn("\u200b", lexed.cleaned_text)
        self.assertNotIn("🔥", lexed.cleaned_text)
        self.assertIn("K12+500", lexed.cleaned_text)
        self.assertIn("JF-N04", lexed.cleaned_text)

        raw_bytes = raw.encode("utf-8")
        for tok in lexed.tokens:
            self.assertEqual(raw[tok.char_start : tok.char_end], tok.raw_slice)
            decoded = raw_bytes[tok.byte_start : tok.byte_end].decode("utf-8")
            self.assertEqual(decoded, tok.raw_slice)

        kinds = {a.kind for a in lexed.stripped_artifacts}
        self.assertEqual(kinds, {"bom", "zero_width", "emoji"})

    def test_combining_diacritic_and_interleaved_zero_width_span(self) -> None:
        raw = "Zone e\u0301 ＪＦ\u200c－Ｎ０５ 控烟"
        lexed, _ = self.lexer.lex_turn(raw)
        raw_bytes = raw.encode("utf-8")

        fan_tokens = [t for t in lexed.tokens if t.kind == "fan_id"]
        self.assertEqual(len(fan_tokens), 1)
        fan = fan_tokens[0]
        self.assertEqual(fan.norm_text, "JF-N05")
        self.assertEqual(raw[fan.char_start : fan.char_end], fan.raw_slice)
        self.assertEqual(raw_bytes[fan.byte_start : fan.byte_end].decode("utf-8"), fan.raw_slice)

    def test_multi_turn_coreference_carries_bore_section_fan_and_hazard(self) -> None:
        turns = [
            "左线K12+600处JF-N04附近货车冒烟怎么处理？",
            "如果烟雾扩到XC-03横通道呢，上游风机能直接反吹吗？",
        ]
        results = self.lexer.lex_conversation(turns)
        self.assertEqual(len(results), 2)
        first, second = results[0], results[1]

        self.assertEqual(first.resolved_bore, "left_bore")
        self.assertEqual(first.resolved_section, "SEC-N2")
        self.assertEqual(first.resolved_fan_ids, ("JF-N04",))
        self.assertEqual(first.resolved_hazard, "fire_smoke")
        self.assertFalse(first.coreference_applied)

        self.assertTrue(second.coreference_applied)
        self.assertEqual(second.resolved_bore, "left_bore")
        self.assertEqual(second.resolved_section, "SEC-N2")
        self.assertEqual(second.resolved_fan_ids, ("JF-N04",))
        self.assertEqual(second.resolved_cross_passages, ("XC-03",))
        self.assertEqual(second.resolved_hazard, "fire_smoke")

    def test_right_bore_mileage_infers_south_section(self) -> None:
        lexed, ctx = self.lexer.lex_turn("右线K11+200一氧化碳超标120ppm，需要加开哪些风机？")
        self.assertEqual(lexed.resolved_bore, "right_bore")
        self.assertEqual(lexed.resolved_section, "SEC-S1")
        self.assertEqual(lexed.resolved_hazard, "co_exceed")
        self.assertEqual(ctx.turn_count, 1)

    def test_exhaust_shaft_detection_from_axial_fan(self) -> None:
        lexed, _ = self.lexer.lex_turn("1号排烟竖井高压变电所倒闸后AX-V1怎么启动？")
        self.assertEqual(lexed.resolved_bore, "exhaust_shaft")
        self.assertEqual(lexed.resolved_section, "SHAFT-V1")
        self.assertIn("AX-V1", lexed.resolved_fan_ids)

    def test_empty_or_whitespace_utterance_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.lexer.lex_turn("   \u200b  ")
        with self.assertRaises(ValueError):
            self.lexer.lex_conversation([])


if __name__ == "__main__":
    unittest.main()
