from __future__ import annotations

import unittest

from ultrasim_app.help_docs import (
    HELP_SECTIONS,
    ensure_help_docs,
    get_doc_path,
    get_root_index_path,
    get_section_index_path,
)


class HelpDocsTests(unittest.TestCase):
    def test_generated_docs_exist_for_every_section_and_entry(self) -> None:
        ensure_help_docs(force=True)

        root_index = get_root_index_path()
        self.assertTrue(root_index.exists())
        self.assertIn("Auri PyMUST Ultrasound Simulator Documentation", root_index.read_text(encoding="utf-8"))

        for section in HELP_SECTIONS:
            section_index = get_section_index_path(section.section_id)
            self.assertTrue(section_index.exists())
            self.assertIn(section.title, section_index.read_text(encoding="utf-8"))
            for entry in section.entries:
                entry_path = get_doc_path(entry.key)
                self.assertTrue(entry_path.exists())
                text = entry_path.read_text(encoding="utf-8")
                self.assertIn(entry.title, text)
                self.assertGreater(len(text.strip()), 80)


if __name__ == "__main__":
    unittest.main()
