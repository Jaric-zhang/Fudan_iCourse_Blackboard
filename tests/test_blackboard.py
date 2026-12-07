import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from blackboard.cli import sample_frame
from blackboard.notes import save_notes
from blackboard.recording import Unavailable, make_clip, published_views, select_camera, stage_views
from blackboard.vision import BoardReader, boxes, catalog_choice, reading, parse_reply


class RecognitionTests(unittest.TestCase):
    def test_nonempty_formula_lists_preserve_uncertain_results(self):
        result = reading([{"latex": "x^2"}, "y=1"])
        self.assertEqual(result, {"status":"readable", "formulas":[
            {"latex":"x^2","uncertain":True}, {"latex":"y=1","uncertain":True}]})
        self.assertEqual(reading({"status":"blank"})["formulas"], [])
        with self.assertRaises(ValueError):
            reading({"unrelated":"text"})
    def test_model_box_formats_and_reasoning_wrapper(self):
        wrapped = '<think>inspect [0]</think>\nHere is the result:\n[{"label":"blackboard","bbox_2d":[0.1,0.2,0.8,0.9]}]'
        self.assertEqual(boxes(parse_reply(wrapped)), [[100, 200, 800, 900]])
        self.assertEqual(boxes([{"label": "projected slide", "bbox_2d": [10, 20, 30, 40]}]), [])
    def test_model_auto_selection_uses_live_catalog(self):
        self.assertEqual(catalog_choice({"data": [{"id": "text-only"}, {"id": "Qwen/Qwen3.5-27B"}]}), "Qwen/Qwen3.5-27B")
        with self.assertRaises(ValueError):
            catalog_choice({"data": [{"id": "text-only"}]})

    def test_only_released_playback_has_streams(self):
        video = {"preview_url": "https://media.example/room.mp4?quality=high", "name": "教师"}
        data = {"video_list": {"v1": video}, "playurl": {"v2": "https://media.example/desktop.mp4"}}
        self.assertFalse(published_views({"code": 7001, "data": data}))
        views = published_views({"code": 0, "data": data})
        self.assertEqual(select_camera(views, ""), "v1")
        self.assertEqual(select_camera(views, "v2"), "v2")
        with self.assertRaises(ValueError):
            select_camera(views, "missing")
        with self.assertRaises(Unavailable):
            select_camera({"screen": ("PPT", "video")}, "")
        self.assertEqual(select_camera({"a": ("a", ""), "b": ("b", "")}, "", lambda key: key == "b"), "b")

    def test_locate_then_read_original_board_pixels(self):
        frame = Image.new("RGB", (1600, 900), "white")
        reader = object.__new__(BoardReader)
        reader.model = "test-model"
        sizes = []
        def fake_ask(image, prompt, validate, limit):
            sizes.append(image.size)
            if validate is boxes:
                return validate({"boards": [[250, 100, 750, 900]]})
            return validate({"status": "readable", "formulas": [{"latex": r"E=mc^2", "uncertain": False}]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(reader, "ask", fake_ask):
            result = reader.analyze(frame, None, Path(tmp), "1000")
            self.assertEqual(sizes, [(1600, 900), (800, 720)])
            self.assertEqual(result[0]["formulas"][0]["latex"], "E=mc^2")
            self.assertTrue((Path(tmp)/"1000-1.jpg").is_file())

    def test_slide_only_and_obscured_board_are_distinct(self):
        reader = object.__new__(BoardReader)
        reader.model = "test-model"
        frame = Image.new("RGB", (300, 200))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(reader, "ask", return_value=[]):
                self.assertEqual(reader.analyze(frame, None, Path(tmp), "0"), [])
            with patch.object(reader, "ask", return_value={"status": "unreadable", "formulas": []}):
                panels = reader.analyze(frame, [0, 0, 1000, 1000], Path(tmp), "1")
                self.assertEqual(panels[0]["status"], "unreadable")
        with self.assertRaises(ValueError):
            reading({"status": "readable", "formulas": [{"latex": "\frac12", "uncertain": True}]})
        with self.assertRaises(ValueError):
            boxes({"boards": [[800, 0, 300, 400]]})

    def test_alignment_across_sample_boundary(self):
        events = [{"time_ms": n, "panels": []} for n in (300000, 310000)]
        speech = [{"start_ms": 309000, "end_ms": 312000, "text": "teacher speech"}]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            save_notes(out, {}, events, speech, 320000)
            timeline = json.loads((out/"timeline.json").read_text(encoding="utf8"))
            self.assertEqual([s["speech_ids"] for s in timeline["samples"]], [[0], [0]])
            self.assertIn("00:05:09,000 --> 00:05:12,000", (out/"speech.srt").read_text())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_real_video_with_separate_audio_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, audio, clip = [root/name for name in ("video.mp4", "audio.m4a", "clip.mp4")]
            for generator, path in [("color=c=green:s=480x240:r=8", video), ("sine=frequency=300", audio)]:
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", generator,
                                "-t", "4", str(path)], check=True)
            streams = {"room": ["-i", str(video)], "sound": ["-i", str(audio)]}
            self.assertAlmostEqual(make_clip(streams, "room", "", 1, 2, clip), 2, delta=0.2)
            self.assertEqual(sample_frame(["-i", str(clip)], 1).size, (480, 240))
            streams["broken"] = ["-i", str(root/"missing.mp4")]
            views = {"broken": ("teacher", ""), "room": ("classroom", ""), "sound": ("sound", "")}
            chosen, sound, staged = stage_views(views, streams, "", "", 1, 2, root, lambda _: True)
            self.assertEqual((chosen, sound), ("room", "sound"))
            self.assertEqual(set(staged), {"room", "sound"})


if __name__ == "__main__":
    unittest.main()
