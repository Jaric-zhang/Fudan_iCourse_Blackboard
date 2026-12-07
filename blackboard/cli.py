import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image

from .notes import save_notes
from .recording import find_recording, login, make_clip, stage_views
from .vision import BoardReader, boxes


def arguments():
    parser = argparse.ArgumentParser(description="Read classroom board formulas and transcribe lecture speech.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="Local classroom MP4, with audio")
    source.add_argument("--course", help="iCourse course ID; otherwise use COURSE_IDS")
    parser.add_argument("--lecture", help="Specific released iCourse lecture ID")
    parser.add_argument("--camera", help="iCourse classroom camera key")
    parser.add_argument("--audio-view", help="Optional separate synchronized iCourse audio camera key")
    parser.add_argument("--start", type=int, default=0, help="Start position in the original recording (seconds)")
    parser.add_argument("--seconds", type=int, default=60, help="Clip duration; 0 for the rest of the lecture")
    parser.add_argument("--interval", type=int, default=20, help="Seconds between blackboard samples")
    parser.add_argument("--roi", default="", help="Fixed board left,top,right,bottom in 0..1000")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--out", type=Path, default=Path("results/notes"))
    parser.add_argument("--encrypted", action="store_true", help="Write only an encrypted ZIP at --out")
    args = parser.parse_args()
    if min(args.start, args.seconds) < 0 or args.interval < 1:
        parser.error("Start/duration must be nonnegative and interval positive.")
    if args.roi:
        try:
            args.roi = boxes({"boards": [[int(x) for x in args.roi.split(",")]]})[0]
        except ValueError:
            parser.error("Use four ordered coordinates from 0 to 1000 for --roi.")
    if args.video and (args.lecture or args.camera or args.audio_view):
        parser.error("Lecture and view selectors apply only to iCourse.")
    if args.out.exists():
        parser.error("Choose a new output path.")
    return args


def sample_frame(source, second):
    proc = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(second),
                           *source, "-map", "0:v:0", "-frames:v", "1",
                           "-f", "image2pipe", "-vcodec", "png", "-threads", "1", "-"],
                          capture_output=True, timeout=90)
    if proc.returncode or not proc.stdout:
        raise RuntimeError(f"Could not decode frame at clip second {second}.")
    with Image.open(io.BytesIO(proc.stdout)) as image:
        return image.convert("RGB")


def encrypt_results(notes, dest):
    from src.data.crypto_box import derive_new_password, encrypt
    zip_path = notes.parent / "notes.zip"
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as z:
        for path in sorted(notes.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(notes))
    stuid, password = os.environ["StuId"], os.environ["UISPsw"]
    if not stuid or not password:
        raise ValueError("The encrypted export needs the subscriber's login configuration.")
    temp = notes.parent / "notes.zip.enc"
    temp.write_bytes(encrypt(zip_path.read_bytes(), derive_new_password(stuid, password)))
    temp.rename(dest)


def run(args):
    from src.ai.transcriber import Transcriber
    reader = BoardReader(args.model)
    dest = args.out.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        work = Path(scratch)
        notes = work / "notes"
        evidence = notes / "boards"
        evidence.mkdir(parents=True)
        clip = work / "clip.mp4"
        clip_start, sound = args.start, args.audio_view
        with contextlib.ExitStack() as stack:
            if args.video:
                if not args.video.is_file():
                    raise ValueError("Local video does not exist.")
                camera, streams, meta = "local", {"local": ["-i", str(args.video.resolve())]}, {"source": "local"}
            else:
                ids = [s.strip() for s in (args.course or os.getenv("COURSE_IDS", "")).split(",") if s.strip()]
                if not ids:
                    raise ValueError("Supply --course or configure COURSE_IDS.")
                print("Opening released iCourse playback.", flush=True)
                client = login()
                stack.callback(client.vpn.session.close)
                views, remote, meta = find_recording(client, ids, args.lecture)
                print(f"Selecting from {len(views)} published playback views.", flush=True)
                def board_visible(stream):
                    try:
                        return bool(reader.locate(sample_frame(stream, 0)))
                    except RuntimeError as exc:
                        print(f"Camera inspection unavailable: {exc}", flush=True)
                        return False
                camera, sound, streams = stage_views(views, remote, args.camera, args.audio_view, args.start,
                                                      args.seconds, work, board_visible)
                meta["camera"], meta["audio_view"] = camera, sound
                clip_start = 0
            length = make_clip(streams, camera, sound, clip_start, args.seconds, clip)
        print(f"Transcribing {length:.1f} seconds of audio locally.", flush=True)
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            _, segments = Transcriber().transcribe_video(str(clip))
        offset = args.start * 1000
        end = offset + round(length * 1000)
        speech = [{**seg, "start_ms": offset + seg["start_ms"], "end_ms": min(end, offset + seg["end_ms"])}
                  for seg in segments if offset + seg["start_ms"] < end]
        events, previous = [], None
        for second in range(0, math.ceil(length), args.interval):
            frame = sample_frame(["-i", str(clip)], second)
            signature = hashlib.sha256(frame.tobytes()).digest()
            at = offset + second * 1000
            event = {"time_ms": at, "panels": []}
            try:
                event["panels"] = events[-1]["panels"] if signature == previous else reader.analyze(frame, args.roi, evidence, str(at))
                previous = signature
            except RuntimeError as exc:
                event["vision_error"] = str(exc)
                previous = None
                print(f"Board sample unavailable: {exc}", flush=True)
            events.append(event)
        meta.update(start_ms=offset, interval_seconds=args.interval, model=reader.model)
        save_notes(notes, meta, events, speech, end)
        if args.encrypted:
            encrypt_results(notes, dest)
        else:
            notes.rename(dest)
        failed = sum("vision_error" in e for e in events)
        counts = {"status": "partial" if failed else "complete", "failed_board_samples": failed,
                  "seconds": round(length, 2), "samples": len(events), "speech_segments": len(speech),
                  "board_samples": sum(bool(e["panels"]) for e in events),
                  "formula_observations": sum(len(p["formulas"]) for e in events for p in e["panels"]),
                  "uncertain_observations": sum(f["uncertain"] for e in events for p in e["panels"] for f in p["formulas"])}
        print(json.dumps(counts), flush=True)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
                summary.write("### Recognition results\n\n" + "\n".join(f"- {k}: {v}" for k, v in counts.items()) + "\n")


if __name__ == "__main__":
    try:
        run(arguments())
    except Exception as exc:
        if not os.getenv("GITHUB_ACTIONS"):
            raise
        from .recording import Unavailable
        safe = isinstance(exc, (Unavailable, ValueError, RuntimeError)) and type(exc).__module__ != "requests.exceptions"
        message = str(exc) if safe else type(exc).__name__
        # Upstream libraries may include signed links, credentials or excerpts in errors.
        if any(word in message.lower() for word in ("http://", "https://", "cookie", "token", "\n")):
            message = type(exc).__name__
        print(f"Recognition failed: {message[:220]}", file=sys.stderr)
        raise SystemExit(1)
