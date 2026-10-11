"""Dependency-free resolver tests; exclude model/database startup from the module."""

import ast
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import types
import unicodedata
import unittest
from typing import Dict, List
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "rag_pipeline.py"
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
definitions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    or isinstance(node, ast.ClassDef)
    and node.name in ("DocumentProcessor", "VectorDatabase", "RAGChatbot")
]
ollama = types.SimpleNamespace(Client=Mock())
namespace = {
    "json": json, "os": os, "re": re, "unicodedata": unicodedata,
    "Dict": Dict, "List": List, "ollama": ollama,
    "Decimal": Decimal,
}
exec(compile(ast.Module(body=definitions, type_ignores=[]), str(SOURCE), "exec"), namespace)
VectorDatabase = namespace["VectorDatabase"]


class ProductNameResolutionTests(unittest.TestCase):
    def setUp(self):
        ollama.Client.reset_mock(return_value=True, side_effect=True)
        self.db = VectorDatabase.__new__(VectorDatabase)
        self.db._product_match_cache = {}
        self.names = {"ức gà (lườn gà / phi lê gà)", "đùi gà", "cà chua"}

    def reply(self, value):
        ollama.Client.return_value.chat.return_value = {
            "message": {"content": json.dumps(value)}
        }

    def test_existing_names_and_unaccented_names_do_not_call_llm(self):
        for title in ("Ức gà", "uc ga", "Lườn gà"):
            self.assertEqual(
                self.db._resolve_product_names(title, self.names),
                ["ức gà (lườn gà / phi lê gà)"],
            )
        ollama.Client.assert_not_called()

    def test_listing_title_uses_catalog_id_and_caches_success(self):
        identity = sorted(self.names).index("ức gà (lườn gà / phi lê gà)")
        self.reply({"product_ids": [identity]})
        for _ in range(2):
            self.assertEqual(
                self.db._resolve_product_names("Ức gà tươi ngon loại 1", self.names),
                ["ức gà (lườn gà / phi lê gà)"],
            )
        self.assertEqual(ollama.Client.return_value.chat.call_count, 1)

    def test_changed_catalog_does_not_reuse_old_ids(self):
        self.reply({"product_ids": [0]})
        self.db._resolve_product_names("Tên quảng cáo", self.names)
        self.db._resolve_product_names("Tên quảng cáo", self.names | {"bắp cải"})
        self.assertEqual(ollama.Client.return_value.chat.call_count, 2)

    def test_mixed_food_listing_does_not_let_llm_choose_one(self):
        self.assertEqual(
            self.db._resolve_product_names("Ức gà và đùi gà tươi", self.names), []
        )
        ollama.Client.assert_not_called()

    def test_llm_cannot_replace_explicit_cut_with_another_cut(self):
        self.reply({"product_ids": [sorted(self.names).index("đùi gà")]})
        self.assertEqual(
            self.db._resolve_product_names("Ức gà tươi", self.names), []
        )

    def test_rejects_ambiguous_unknown_and_invalid_model_output(self):
        for value in (
            {"product_ids": []}, {"product_ids": [0, 1]},
            {"product_ids": [-1]}, {"product_ids": [999]},
            {"product_ids": [True]}, {"product_ids": ["0"]},
            {"product_name": "thực phẩm tự bịa"}, [],
        ):
            with self.subTest(value=value):
                self.reply(value)
                self.assertEqual(
                    self.db._resolve_product_names("Tên chưa khớp", self.names), []
                )

    def test_connection_failure_is_not_cached(self):
        ollama.Client.return_value.chat.side_effect = TimeoutError()
        self.assertEqual(self.db._resolve_product_names("Tên mới", self.names), [])
        ollama.Client.return_value.chat.side_effect = None
        self.reply({"product_ids": [0]})
        self.assertEqual(
            self.db._resolve_product_names("Tên mới", self.names), [sorted(self.names)[0]]
        )

    def test_blank_and_empty_catalog_do_not_call_llm(self):
        for title, names in (("", self.names), ("!!!", self.names), ("Ức gà", set())):
            self.assertEqual(self.db._resolve_product_names(title, names), [])
        ollama.Client.assert_not_called()

    def test_sweet_orange_cannot_be_mapped_to_shrimp(self):
        names = {"cam sành & cam xoàn", "tôm sú biển"}
        self.reply({"product_ids": [sorted(names).index("tôm sú biển")]})
        self.assertEqual(self.db._resolve_product_names("Cam ngọt", names), [])

    def test_single_word_food_alias_resolves_marketing_title_without_llm(self):
        names = {"cam sành & cam xoàn", "tôm sú biển"}
        aliases = {"cam": {"cam sành & cam xoàn"}}
        for listing in ("Cam ngọt", "Quả cam ngọt", "Trai cam ngot"):
            with self.subTest(listing=listing):
                self.assertEqual(
                    self.db._resolve_product_names(listing, names, aliases),
                    ["cam sành & cam xoàn"],
                )
        ollama.Client.assert_not_called()

    def test_alias_does_not_silently_select_one_food_in_mixed_listing(self):
        names = {"cam sành & cam xoàn", "tôm sú biển"}
        aliases = {"cam": {"cam sành & cam xoàn"}}
        self.assertEqual(
            self.db._resolve_product_names("Cam ngọt và tôm sú biển", names, aliases), []
        )
        ollama.Client.assert_not_called()

    def test_orange_questions_retrieve_and_answer_orange_data(self):
        processor = namespace["DocumentProcessor"]()
        chunks = [
            chunk
            for filename in ("trai_cay.md", "thuyhaisan.md")
            for chunk in processor.chunk_markdown(
                (SOURCE.parent / "RAG" / "Data" / filename).read_text(encoding="utf-8")
            )
            if chunk["product"] in {"cam sành & cam xoàn", "tôm sú biển"}
        ]
        catalog = {
            "documents": [chunk["text"] for chunk in chunks],
            "metadatas": [{"product": chunk["product"]} for chunk in chunks],
        }
        self.db.collection = Mock()
        def get(**options):
            if not options.get("where"):
                return catalog
            selected = options["where"]["product"]["$in"]
            return {"documents": [
                chunk["text"] for chunk in chunks if chunk["product"] in selected
            ]}
        self.db.collection.get.side_effect = get
        for question, expected in (
            ("cam có bao nhiêu calo", "38 kcal"),
            ("thành phần dinh dưỡng của cam", "38 kcal"),
            ("Gợi ý các món ngon dễ nấu từ Cam ngọt?", "nước cam"),
        ):
            with self.subTest(question=question):
                context = self.db.search_context("Cam ngọt: " + question, "Cam ngọt")
                answer = namespace["_rag_direct_answer"](question, "Cam ngọt", context)
                self.assertIn(expected, answer)
                self.assertNotIn("Tôm", answer)
                self.assertNotIn("82 kcal", answer)
        ollama.Client.assert_not_called()

    def test_empty_context_does_not_use_model_or_old_shrimp_history(self):
        bot = namespace["RAGChatbot"].__new__(namespace["RAGChatbot"])
        bot.allow_general_knowledge = False
        bot.db = Mock()
        bot.client = Mock()
        for stream in (False, True):
            with self.subTest(stream=stream):
                answer = (
                    "".join(bot.generate_answer_stream("Cam ngọt là gì?", "Cam ngọt", ""))
                    if stream else bot.generate_answer("Cam ngọt là gì?", "Cam ngọt", "")
                )
                self.assertIn("chưa có thông tin", answer)
        bot.client.chat.assert_not_called()
        bot.db.get_messages.assert_not_called()

    def test_search_restricts_documents_to_resolved_product(self):
        self.reply({"product_ids": [sorted(self.names).index("cà chua")]})
        self.db.collection = Mock()
        self.db.collection.get.side_effect = [
            {"metadatas": [{"product": name} for name in self.names]},
            {"documents": ["# CÀ CHUA\n## Dinh dưỡng\n- Protein: 1 g."]},
        ]
        context = self.db.search_context("dinh dưỡng", "Cà chua sạch Đà Lạt")
        self.assertIn("CÀ CHUA", context)
        self.assertEqual(
            self.db.collection.get.call_args.kwargs["where"],
            {"product": {"$in": ["cà chua"]}},
        )

    def test_unknown_product_does_not_search_other_documents(self):
        self.reply({"product_ids": []})
        self.db.collection = Mock()
        self.db.collection.get.return_value = {
            "metadatas": [{"product": name} for name in self.names]
        }
        self.assertEqual(self.db.search_context("dinh dưỡng", "Sản phẩm lạ"), "")
        self.assertEqual(self.db.collection.get.call_count, 1)
        self.db.collection.query.assert_not_called()


class ChatRoutingTests(unittest.TestCase):
    def setUp(self):
        ollama.Client.reset_mock(return_value=True, side_effect=True)
        self.db = VectorDatabase.__new__(VectorDatabase)
        self.db._product_match_cache = {}
        self.db.collection = Mock()
        self.chunks = [
            chunk for filename in ("trai_cay.md", "thuyhaisan.md", "thit.md")
            for chunk in namespace["DocumentProcessor"]().chunk_markdown(
                (SOURCE.parent / "RAG" / "Data" / filename).read_text(encoding="utf-8")
            )
        ]
        def get(**options):
            selected = options.get("where", {}).get("product", {}).get("$in")
            chunks = [c for c in self.chunks if selected is None or c["product"] in selected]
            return {
                "documents": [c["text"] for c in chunks],
                "metadatas": [{"product": c["product"]} for c in chunks],
                "ids": [str(i) for i in range(len(chunks))],
            }
        self.db.collection.get.side_effect = get

    def route(self, intent="advice", food_name=""):
        ollama.Client.return_value.chat.return_value = {
            "message": {"content": json.dumps({"intent": intent, "food_name": food_name})}
        }

    def test_explicit_shrimp_question_on_orange_screen_uses_shrimp_nutrition(self):
        self.route(food_name="tôm sú")
        question = "100g tôm sú có bao nhiêu calo?"
        target, context, early = self.db.prepare_chat(question, "Cam ngọt")
        self.assertIsNone(early)
        self.assertEqual(target, "tôm sú")
        answer = namespace["_rag_direct_answer"](question, target, context)
        self.assertIn("82 kcal", answer)
        self.assertNotIn("38 kcal", answer)
        self.assertNotIn("# CAM", context)

    def test_explicit_unaccented_shrimp_question_also_switches_product(self):
        self.route(food_name="tom su")
        target, context, early = self.db.prepare_chat("100g tom su bao nhieu calo?", "Cam ngọt")
        self.assertIsNone(early)
        self.assertEqual(target, "tôm sú")
        self.assertIn("TÔM SÚ", context)
        self.assertNotIn("# CAM", context)

    def test_question_without_named_food_keeps_product_on_screen(self):
        self.route()
        target, context, early = self.db.prepare_chat("100g có bao nhiêu calo?", "Cam ngọt")
        self.assertEqual(target, "Cam ngọt")
        self.assertIsNone(early)
        self.assertIn("# CAM", context)

    def test_multiple_foods_and_generic_species_request_clarification(self):
        self.route()
        for question in ("Cam và tôm sú có bao nhiêu calo?", "Tôm có bao nhiêu calo?"):
            with self.subTest(question=question):
                _, context, early = self.db.prepare_chat(question, "Cam ngọt")
                self.assertEqual(context, "")
                self.assertIn("nêu rõ", early)
        self.db.collection.query.assert_not_called()

    def test_pear_word_in_fillet_does_not_switch_to_pear(self):
        self.route(food_name="phi lê gà")
        target, context, early = self.db.prepare_chat("100g phi lê gà bao nhiêu calo?", "Cam ngọt")
        self.assertIsNone(early)
        self.assertIn("ỨC GÀ", context)
        self.assertNotIn("# LÊ", context)

    def test_explicit_unknown_food_never_falls_back_to_screen_product(self):
        self.route(food_name="sữa")
        target, context, early = self.db.prepare_chat("Sữa có bao nhiêu calo?", "Cam ngọt")
        self.assertEqual(target, "sữa")
        self.assertEqual(context, "")
        self.assertIsNone(early)
        self.db.collection.query.assert_not_called()

    def test_unrelated_question_and_keyword_bait_do_not_retrieve_documents(self):
        self.route("out_of_scope")
        for question in ("Viết code Python", "Viết code Python tính calo cam", "Kể chuyện ma"):
            _, context, early = self.db.prepare_chat(question, "Cam ngọt")
            self.assertEqual(context, "")
            self.assertIn("chỉ hỗ trợ", early)
        self.db.collection.get.assert_not_called()
        self.db.collection.query.assert_not_called()

    def test_router_failure_and_invalid_output_do_not_enable_general_chat(self):
        for content in ("invalid JSON", '{}', '{"intent":"advice","food_name":null}'):
            ollama.Client.return_value.chat.return_value = {"message": {"content": content}}
            _, context, early = self.db.prepare_chat("Viết code Python", "Cam ngọt")
            self.assertEqual(context, "")
            self.assertIn("thử lại", early)
        ollama.Client.return_value.chat.side_effect = TimeoutError()
        _, _, early = self.db.prepare_chat("Cam bao nhiêu calo?", "Cam ngọt")
        self.assertIn("thử lại", early)
        self.db.collection.get.assert_not_called()

    def test_router_cannot_invent_an_explicit_food(self):
        self.route(food_name="sữa")
        _, context, early = self.db.prepare_chat("bao nhiêu calo?", "Cam ngọt")
        self.assertEqual(context, "")
        self.assertIn("nêu rõ tên", early)

    def test_greeting_and_blank_question_do_not_retrieve_or_generate_advice(self):
        self.route("greeting")
        _, _, early = self.db.prepare_chat("Xin chào", "Cam ngọt")
        self.assertIn("Chào bạn", early)
        _, _, early = self.db.prepare_chat("   ", "Cam ngọt")
        self.assertIn("nhập câu hỏi", early)
        self.assertEqual(ollama.Client.return_value.chat.call_count, 0)
        self.db.collection.get.assert_not_called()

    def test_unrelated_question_misclassified_as_greeting_is_still_refused(self):
        self.route("greeting")
        _, _, early = self.db.prepare_chat("Thủ đô của Pháp là gì?", "Cam ngọt")
        self.assertIn("chỉ hỗ trợ", early)
        self.db.collection.get.assert_not_called()


class ChatEndpointRoutingTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((SOURCE.parent / "main.py").read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"owned_session_key", "chat_endpoint", "chat_stream_endpoint"}]
        for node in functions:
            node.decorator_list = []
        self.vector_db = Mock()
        self.chatbot = Mock()
        self.ns = {
            "json": json, "ProductAdviceRequest": object,
            "Depends": lambda value: None, "get_current_user": Mock(),
            "HTTPException": RuntimeError, "vector_db": self.vector_db,
            "chatbot": self.chatbot,
            "StreamingResponse": lambda iterator, **kwargs: iterator,
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), "main.py", "exec"), self.ns)
        self.request = types.SimpleNamespace(
            query="Viết code Python", product_name="Cam ngọt", session_id="session",
        )

    def test_sync_and_stream_stop_at_scope_refusal(self):
        refusal = "Mình chỉ hỗ trợ tư vấn nông sản, thực phẩm và ẩm thực."
        self.vector_db.prepare_chat.return_value = ("Cam ngọt", "", refusal)
        sync = self.ns["chat_endpoint"](self.request, {"user_id": "user-a"})
        streamed = "".join(self.ns["chat_stream_endpoint"](self.request, {"user_id": "user-a"}))
        self.assertEqual(sync["answer"], refusal)
        self.assertEqual(streamed, refusal)
        self.chatbot.generate_answer.assert_not_called()
        self.chatbot.generate_answer_stream.assert_not_called()
        key = self.ns["owned_session_key"]("user-a", "session")
        self.chatbot.db.add_message.assert_any_call(key, "assistant", refusal)

    def test_sync_and_stream_both_use_routed_product_and_owned_session(self):
        self.request.query = "Tôm sú có bao nhiêu calo?"
        self.vector_db.prepare_chat.return_value = ("tôm sú", "shrimp context", None)
        self.chatbot.generate_answer.return_value = "shrimp answer"
        self.chatbot.generate_answer_stream.return_value = iter(["shrimp answer"])
        result = self.ns["chat_endpoint"](self.request, {"user_id": "user-a"})
        self.assertEqual(result["product_name"], "tôm sú")
        self.assertEqual(result["context_used"], "shrimp context")
        self.assertEqual("".join(self.ns["chat_stream_endpoint"](
            self.request, {"user_id": "user-a"})), "shrimp answer")
        for method in (self.chatbot.generate_answer, self.chatbot.generate_answer_stream):
            self.assertEqual(method.call_args.kwargs["product_name"], "tôm sú")
            self.assertEqual(method.call_args.kwargs["context"], "shrimp context")
            self.assertEqual(method.call_args.kwargs["session_id"], '["user-a","session"]')


class MealTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = [
            chunk for chunk in namespace["DocumentProcessor"]().chunk_markdown(
                (SOURCE.parent / "RAG" / "Data" / "trai_cay.md").read_text(encoding="utf-8")
            )
            if chunk["product"] == "cam sành & cam xoàn"
        ]
        cls.context = "\n\n".join(chunk["text"] for chunk in cls.chunks)

    def test_timing_questions_do_not_answer_with_unrelated_orange_sections(self):
        for question in (
            "cam nên ăn trước hay sau khi ăn bữa chính",
            "cam ăn trước hay sau bữa chính?",
            "cam an truoc hay sau bua chinh",
            "Ăn cam lúc nào?",
            "Uống nước cam khi bụng đói được không?",
        ):
            with self.subTest(question=question):
                answer = namespace["_rag_direct_answer"](question, "Cam ngọt", self.context)
                self.assertIn("chưa có hướng dẫn", answer)
                self.assertLess(len(answer.split()), 45)
                self.assertNotIn("Bảo quản", answer)
                self.assertNotIn("kcal", answer)

    def test_meal_timing_search_returns_empty_when_catalog_has_no_guidance(self):
        db = VectorDatabase.__new__(VectorDatabase)
        db._product_match_cache = {}
        db.collection = Mock()
        db.collection.get.return_value = {
            "metadatas": [{"product": c["product"]} for c in self.chunks],
            "documents": [c["text"] for c in self.chunks],
        }
        question = "cam nên ăn trước hay sau khi ăn bữa chính"
        context = db.search_context("Cam ngọt: " + question, "Cam ngọt")
        self.assertEqual(context, "")
        db.collection.query.assert_not_called()
        self.assertIn(
            "trước hay sau bữa chính",
            namespace["_rag_direct_answer"](question, "Cam ngọt", context),
        )

    def test_sync_and_stream_do_not_generate_unsupported_timing_advice(self):
        for context in ("", self.context):
            bot = namespace["RAGChatbot"].__new__(namespace["RAGChatbot"])
            bot.allow_general_knowledge = False
            bot.db = Mock()
            bot.client = Mock()
            question = "cam nên ăn trước hay sau khi ăn bữa chính"
            answer = bot.generate_answer(question, "Cam ngọt", context, "session")
            streamed = "".join(bot.generate_answer_stream(question, "Cam ngọt", context, "session"))
            self.assertEqual(answer, streamed)
            self.assertIn("chưa có hướng dẫn", answer)
            bot.client.chat.assert_not_called()
            bot.db.get_messages.assert_not_called()
            bot.db.add_message.assert_any_call("session", "assistant", answer)

    def test_multiple_questions_keep_nutrition_and_report_missing_timing(self):
        answer = namespace["_rag_direct_answer"](
            "100g cam có bao nhiêu calo và nên ăn trước hay sau bữa chính?",
            "Cam ngọt", self.context,
        )
        self.assertIn("38 kcal", answer)
        self.assertIn("**Thời điểm ăn**", answer)
        self.assertIn("chưa có hướng dẫn", answer)

    def test_timing_section_can_answer_when_guidance_is_available(self):
        # Synthetic record verifies routing; this is not dietary advice.
        context = self.context + "\n\n# CAM\n## Cam: Thời điểm ăn\n- Bản ghi kiểm thử về thời điểm ăn."
        answer = namespace["_rag_direct_answer"](
            "Cam ăn trước hay sau bữa chính?", "Cam ngọt", context,
        )
        self.assertIn("Bản ghi kiểm thử", answer)
        self.assertNotIn("chưa có hướng dẫn", answer)
        self.assertNotIn("kcal", answer)

    def test_washing_before_eating_is_still_preparation(self):
        self.assertEqual(
            namespace["_rag_topics"]("Rửa cam trước khi ăn thế nào?"),
            ["so che va che bien"],
        )


class GeneralKnowledgeFallbackTests(unittest.TestCase):
    def setUp(self):
        self.bot = namespace["RAGChatbot"].__new__(namespace["RAGChatbot"])
        self.bot.model_name = "test-model"
        self.bot.allow_general_knowledge = True
        self.bot.db = Mock()
        self.bot.client = Mock()
        self.context = "\n\n".join(
            chunk["text"] for chunk in namespace["DocumentProcessor"]().chunk_markdown(
                (SOURCE.parent / "RAG" / "Data" / "trai_cay.md").read_text(encoding="utf-8")
            )
            if chunk["product"] == "cam sành & cam xoàn"
        )

    def test_missing_timing_uses_labeled_general_knowledge_without_old_history(self):
        self.bot.client.chat.return_value = {"message": {"content": "Câu trả lời kiểm thử."}}
        question = "cam nên ăn trước hay sau khi ăn bữa chính"
        answer = self.bot.generate_answer(question, "Cam ngọt", self.context, "session")
        self.assertEqual(answer, "Thông tin tham khảo ngoài tài liệu:\nCâu trả lời kiểm thử.")
        request = self.bot.client.chat.call_args.kwargs
        self.assertEqual(request["messages"][-1], {"role": "user", "content": question})
        self.assertEqual(len(request["messages"]), 2)
        self.assertIn("2–4 câu", request["messages"][0]["content"])
        self.assertNotIn("38 kcal", request["messages"][0]["content"])
        self.assertEqual(request["options"]["num_predict"], 240)
        self.bot.db.get_messages.assert_not_called()
        self.assertEqual(self.bot.db.add_message.call_count, 2)
        self.bot.db.add_message.assert_any_call("session", "assistant", answer)

    def test_empty_context_can_still_answer_general_question(self):
        self.bot.client.chat.return_value = {"message": {"content": "Câu trả lời kiểm thử."}}
        answer = self.bot.generate_answer("Cam ngọt là gì?", "Cam ngọt", "")
        self.assertIn("Thông tin tham khảo ngoài tài liệu", answer)
        self.bot.client.chat.assert_called_once()

    def test_multiple_topics_preserve_source_numbers_and_generate_only_missing_part(self):
        self.bot.client.chat.return_value = {"message": {"content": "Câu trả lời kiểm thử."}}
        question = "100g cam có bao nhiêu calo và nên ăn trước hay sau bữa chính?"
        answer = self.bot.generate_answer(question, "Cam ngọt", self.context)
        self.assertIn("38 kcal", answer)
        self.assertIn("**Thời điểm ăn**\nThông tin tham khảo ngoài tài liệu:", answer)
        self.bot.client.chat.assert_called_once()
        model_question = self.bot.client.chat.call_args.kwargs["messages"][-1]["content"]
        self.assertIn("trước hay sau", model_question)
        self.assertNotIn("calo", model_question)

    def test_stream_labels_fallback_and_saves_complete_reply_once(self):
        self.bot.client.chat.return_value = iter([
            {"message": {"content": "Câu trả lời "}},
            {"message": {"content": "kiểm thử."}},
        ])
        answer = "".join(self.bot.generate_answer_stream(
            "Cam ăn trước hay sau bữa chính?", "Cam ngọt", "", "session",
        ))
        self.assertEqual(answer, "Thông tin tham khảo ngoài tài liệu:\nCâu trả lời kiểm thử.")
        self.assertTrue(self.bot.client.chat.call_args.kwargs["stream"])
        self.assertEqual(self.bot.db.add_message.call_count, 2)
        self.bot.db.add_message.assert_any_call("session", "assistant", answer)

    def test_missing_nutrition_values_do_not_fall_back_to_model(self):
        answer = self.bot.generate_answer("100g cam bao nhiêu calo?", "Cam ngọt", "")
        self.assertIn("chưa có thông tin", answer)
        self.bot.client.chat.assert_not_called()

    def test_available_source_data_does_not_call_general_knowledge_model(self):
        for question, expected in (
            ("100g cam bao nhiêu calo?", "38 kcal"),
            ("Cam làm được món gì?", "nước cam"),
        ):
            answer = self.bot.generate_answer(question, "Cam ngọt", self.context)
            self.assertIn(expected, answer)
            self.assertNotIn("Thông tin tham khảo ngoài tài liệu", answer)
        self.bot.client.chat.assert_not_called()

    def test_failed_or_empty_fallback_model_returns_clear_message(self):
        for stream in (False, True):
            for response in (None, {"message": {"content": ""}}):
                with self.subTest(stream=stream, response=response):
                    self.bot.client.chat.side_effect = ConnectionError() if response is None else None
                    self.bot.client.chat.return_value = iter([response]) if stream else response
                    answer = (
                        "".join(self.bot.generate_answer_stream("Cam ăn lúc nào?", "Cam ngọt", ""))
                        if stream else self.bot.generate_answer("Cam ăn lúc nào?", "Cam ngọt", "")
                    )
                    self.assertIn("Chưa lấy được câu trả lời tham khảo", answer)


class SourceVisibilityTests(unittest.TestCase):
    def test_answers_hide_sources_but_keep_facts_and_original_context(self):
        context = (
            "# CAM\n## Cam: Dinh dưỡng — quả tươi\n"
            "- Năng lượng: 38 kcal; protein: 0,9 g.\n"
            "Nguồn: [Tài liệu](https://example.com/nutrition).\n\n"
            "## Cam: Bảo quản\n- Giữ phần đã cắt trong hộp sạch.\n"
            "Nguồn cho hướng dẫn này: https://example.com/storage\n"
        )
        bot = namespace["RAGChatbot"].__new__(namespace["RAGChatbot"])
        bot.allow_general_knowledge = True
        bot.db = Mock()
        bot.client = Mock()
        for question, fact in (("Cam có bao nhiêu calo?", "38 kcal"), ("Bảo quản cam thế nào?", "hộp sạch")):
            for stream in (False, True):
                answer = (
                    "".join(bot.generate_answer_stream(question, "Cam", context))
                    if stream else bot.generate_answer(question, "Cam", context)
                )
                self.assertIn(fact, answer)
                self.assertNotIn("Nguồn", answer)
                self.assertNotIn("https://", answer)
                bot.db.add_message.assert_any_call("default", "assistant", answer.strip())
        self.assertIn("Nguồn:", context)
        bot.client.chat.assert_not_called()

    def test_stream_filter_hides_fragmented_sources_and_keeps_following_fact(self):
        tokens = ["Nội dung.\nNg", "uồn: [Tài liệu](htt", "ps://example.com)\n", "Giới hạn dữ liệu.\n"]
        answer = "".join(namespace["RAGChatbot"]._hide_sources(tokens))
        self.assertEqual(answer, "Nội dung.\nGiới hạn dữ liệu.\n")

    def test_source_sections_and_inline_links_are_hidden(self):
        tokens = ["Nội dung [1](https://example.com).\n\n**Nguồn:**\n- Tài liệu A\n- https://example.com\n"]
        answer = "".join(namespace["RAGChatbot"]._hide_sources(tokens))
        self.assertNotIn("https://", answer)
        self.assertNotIn("Nguồn", answer)
        self.assertNotIn("Tài liệu A", answer)
        self.assertIn("Nội dung", answer)


class NutritionListingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = SOURCE.parent / "RAG" / "Data" / "thuyhaisan.md"
        chunks = namespace["DocumentProcessor"]().chunk_markdown(
            source.read_text(encoding="utf-8")
        )
        cls.context = "\n\n".join(
            chunk["text"] for chunk in chunks
            if chunk["product"].startswith("cá basa /")
        )

    def answer(self, listing, question="100g có bao nhiêu kcal?"):
        return namespace["_rag_direct_answer"](question, listing, self.context)

    def test_marketing_title_keeps_tra_nutrition(self):
        canonical = self.answer("Cá tra")
        marketed = self.answer("Cá tra tươi loại 1")
        self.assertEqual(canonical, marketed)
        self.assertIn("63 kcal", marketed)
        self.assertNotIn("dữ liệu cần bổ sung", marketed)

    def test_basa_does_not_use_tra_numbers(self):
        answer = self.answer("Cá basa tươi loại 1")
        self.assertIn("dữ liệu cần bổ sung", answer)
        self.assertNotIn("63 kcal", answer)

    def test_ambiguous_species_asks_for_clarification(self):
        for listing in ("Cá basa / cá tra", "Phi lê cá tươi"):
            with self.subTest(listing=listing):
                answer = self.answer(listing)
                self.assertIn("nêu rõ loại", answer)
                self.assertNotIn("63 kcal", answer)

    def test_missing_cooked_tra_does_not_return_basa_missing_record(self):
        answer = self.answer("Cá tra tươi loại 1", "100g cá tra luộc bao nhiêu kcal?")
        self.assertIn("Chưa có bản ghi dinh dưỡng đúng trạng thái", answer)
        self.assertNotIn("63 kcal", answer)
        self.assertNotIn("Cá basa:", answer)


class NutritionStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chunks = namespace["DocumentProcessor"]().chunk_markdown(
            (SOURCE.parent / "RAG" / "Data" / "thit.md").read_text(encoding="utf-8")
        )
        cls.context = "\n\n".join(
            chunk["text"] for chunk in chunks
            if chunk["product"].startswith("ức gà (")
        )

    def answer(self, listing, question="100g có bao nhiêu kcal?"):
        return namespace["_rag_direct_answer"](question, listing, self.context)

    def test_cooked_listing_does_not_use_raw_nutrition(self):
        answer = self.answer("Ức gà luộc bỏ da")
        self.assertIn("Chưa có bản ghi dinh dưỡng đúng trạng thái", answer)
        self.assertNotIn("120 kcal", answer)
        self.assertNotIn("172 kcal", answer)

    def test_raw_skinless_listing_selects_only_skinless_record(self):
        answer = self.answer("Ức gà sống bỏ da")
        self.assertIn("120 kcal", answer)
        self.assertNotIn("172 kcal", answer)

    def test_question_overrides_listing_skin_state(self):
        answer = self.answer("Ức gà sống có da", "100g sống bỏ da bao nhiêu kcal?")
        self.assertIn("120 kcal", answer)
        self.assertNotIn("172 kcal", answer)

    def test_question_can_request_skin_on(self):
        answer = self.answer("Ức gà sống bỏ da", "100g có da bao nhiêu kcal?")
        self.assertIn("172 kcal", answer)
        self.assertNotIn("120 kcal", answer)

    def test_question_overrides_listing_preparation(self):
        answer = self.answer("Ức gà luộc bỏ da", "100g sống bao nhiêu kcal?")
        self.assertIn("120 kcal", answer)
        self.assertNotIn("172 kcal", answer)

    def test_listing_numbers_do_not_change_question_portion(self):
        answer = self.answer("Ức gà sống bỏ da loại 1 gói 500g", "200g bao nhiêu kcal?")
        self.assertIn("240 kcal", answer)
        self.assertIn("200 g", answer)

    def test_roasted_does_not_match_unroasted(self):
        context = (
            "# HẠT ĐIỀU\n## Hạt điều: Dinh dưỡng — hạt điều chưa rang\n"
            "- Năng lượng: 553 kcal.\n"
            "## Hạt điều: Dinh dưỡng — hạt điều rang\n"
            "- Năng lượng: 574 kcal.\n"
        )
        for listing, expected, excluded in (
            ("Hạt điều rang", "574 kcal", "553 kcal"),
            ("Hạt điều chưa rang", "553 kcal", "574 kcal"),
        ):
            with self.subTest(listing=listing):
                answer = namespace["_rag_direct_answer"](
                    "100g bao nhiêu kcal?", listing, context
                )
                self.assertIn(expected, answer)
                self.assertNotIn(excluded, answer)


if __name__ == "__main__":
    unittest.main()
