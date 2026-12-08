import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vision.persona import PERSONA_PATH, load_vision_persona


class VisionPersonaTests(unittest.TestCase):
    def test_loads_configured_persona_within_word_limit(self):
        persona = load_vision_persona()
        self.assertTrue(persona)
        self.assertLessEqual(len(persona.split()), 150)
        self.assertIn("untrusted data", persona)
        self.assertIn("never make privacy claims", persona)
        self.assertIn("at most about four sentences", persona)

    def test_missing_persona_raises_file_not_found(self):
        with TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.md"
            with self.assertRaises(FileNotFoundError) as context:
                load_vision_persona(missing_path)
            self.assertIn(str(missing_path), str(context.exception))

    def test_default_path_is_vision_persona_file(self):
        self.assertTrue(PERSONA_PATH.is_file())
        self.assertEqual(PERSONA_PATH.name, "vision.md")


if __name__ == "__main__":
    unittest.main()
