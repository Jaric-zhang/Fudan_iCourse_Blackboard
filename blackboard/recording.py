"""Select a released classroom recording and extract a synchronized clip."""
import contextlib
import json
import os
import re
import subprocess
import time
from urllib.parse import urlsplit


class Unavailable(RuntimeError):
    pass


def published_views(reply):
    if str(reply.get("code")) != "0":
        return {}
    info = reply.get("data") or {}
    views = {}
    seen = set()
    for field in ("video_list", "playurl"):
        items = info.get(field) or {}
        pairs = items.items() if isinstance(items, dict) else enumerate(items)
        for key, item in pairs:
            url = item.get("preview_url") if isinstance(item, dict) else item
            if not isinstance(url, str):
                continue
            url = "https:" + url if url.startswith("//") else url
            parts = urlsplit(url)
            if parts.scheme not in {"http", "https"} or not parts.netloc or not parts.path.lower().endswith(".mp4"):
                continue
            if url in seen:
                continue
            label = str(key)
            if isinstance(item, dict):
                label += " " + " ".join(str(item.get(k) or "") for k in ("name", "title", "type_name", "video_name"))
            view_id = str(key) if str(key) not in views else f"{field}-{key}"
            views[view_id] = (label.strip(), url)
            seen.add(url)
    return views


def select_camera(views, requested, board_visible=None):
    if requested:
        if requested not in views:
            raise ValueError("Unknown camera key. Available: " + ", ".join(views))
        return requested
    for pattern in [r"blackboard|teacher|instructor|板书|黑板|教师|老师", r"panorama|classroom|combined|全景|教室|合成"]:
        for key, (label, _) in views.items():
            if re.search(pattern, label, re.I):
                return key
    candidates = [k for k, (label, _) in views.items()
                  if not re.search(r"ppt|slides?|desktop|screen|电脑|课件|投影|学生|student", label, re.I)]
    if len(candidates) == 1:
        return candidates[0]
    if candidates and board_visible:
        for key in candidates:
            if board_visible(key):
                return key
        return candidates[0]
    raise Unavailable("Select a classroom camera explicitly. Available keys: " + ", ".join(views))


def find_recording(client, course_ids, lecture_id):
    for course in course_ids:
        course_info = client.get_course_detail(course)
        lectures = sorted(course_info["lectures"], key=lambda x: (x["date"], str(x["sub_id"])), reverse=True)
        for lecture in lectures:
            sub = str(lecture["sub_id"])
            if not lecture["has_playback"] or (lecture_id and sub != lecture_id):
                continue
            response = client.vpn.get(client.base_url + "/courseapi/v3/portal-home-setting/get-sub-info",
                                      params={"course_id": course, "sub_id": sub})
            response.raise_for_status()
            reply = response.json()
            views = published_views(reply)
            if not views:
                continue
            stamp = (reply.get("data") or {}).get("now")
            def stream(key):
                signed = client.sign_video_url(views[key][1], now=int(stamp) if stamp else None)
                url, headers = client.get_stream_params(signed)
                return ["-rw_timeout", "30000000", "-headers", headers, "-i", url]
            streams = {key: stream(key) for key in views}
            return views, streams, {"course_id": course, "lecture_id": sub, "date": lecture["date"],
                                    "title": lecture["sub_title"], "views": list(views)}
    raise Unavailable("No released recording with a published MP4 found for the selected course/lecture.")


def login():
    from src.api.webvpn import WebVPNSession
    from src.api.icourse import ICourseClient
    for attempt in range(5):
        vpn = WebVPNSession()
        try:
            with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
                vpn.login()
                vpn.authenticate_icourse()
            return ICourseClient(vpn)
        except RuntimeError as exc:
            vpn.session.close()
            if not str(exc).startswith("WebVPN session cold") or attempt == 4:
                raise
            print("WebVPN session not ready; retrying with a fresh session.", flush=True)
            time.sleep(5)
        except Exception:
            vpn.session.close()
            raise


def probe(source):
    run = subprocess.run(["ffprobe", "-v", "error", *source, "-show_entries",
                          "format=duration:stream=codec_type", "-of", "json"],
                         capture_output=True, timeout=90)
    if run.returncode:
        raise Unavailable("Could not open the selected playback stream.")
    info = json.loads(run.stdout)
    return float(info["format"]["duration"]), {s["codec_type"] for s in info["streams"]}


def media_error(stderr):
    message = stderr.decode(errors="replace").lower()
    match = re.search(r"\b(?:http error|server returned|http/\d\.\d)\s+(\d{3})", message)
    if match:
        return "HTTP " + match.group(1)
    for detail in ("invalid data", "timed out", "not found", "connection reset", "end of file",
                   "moov atom not found", "immediate exit", "could not seek", "does not contain any stream"):
        if detail in message:
            return detail
    return "media decode failed"


def stage_views(views, streams, requested, audio_view, start, seconds, work, inspect_frame):
    """Read authorized playback once before model calls; inspect only local clips."""
    ready, kinds = {}, {}
    order = list(streams)
    if requested and requested not in views:
        raise ValueError("Unknown requested camera.")
    if audio_view and audio_view not in views:
        raise ValueError("Unknown requested audio view.")

    def stage(key):
        if key in ready:
            return ready[key]
        target = work / f"view-{order.index(key)}.mkv"
        command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), *streams[key]]
        if seconds:
            command += ["-t", str(seconds)]
        command += ["-map", "0:v:0?", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "ultrafast",
                    "-crf", "17", "-c:a", "aac", "-threads", "2", "-y", str(target)]
        proc = subprocess.run(command, capture_output=True, timeout=max(180, seconds * 3 + 120) if seconds else 14400)
        ready[key] = None
        if proc.returncode or not target.is_file() or not target.stat().st_size:
            print(f"Published view {order.index(key)+1}: {media_error(proc.stderr)}.", flush=True)
            return None
        local = ["-i", str(target)]
        try:
            duration, types = probe(local)
        except (Unavailable, KeyError, ValueError):
            print(f"Published view {order.index(key)+1}: empty or undecodable clip.", flush=True)
            return None
        if duration > 0:
            ready[key], kinds[key] = local, types
        return ready[key]

    candidates = []
    for key, (label, _) in views.items():
        if not re.search(r"ppt|slides?|desktop|screen|课件|投影|学生|student", label, re.I):
            candidates.append(key)
    try:
        preferred = select_camera(views, requested)
    except Unavailable:
        preferred = None
    if preferred:
        candidates = [preferred] if requested else [preferred] + [k for k in candidates if k != preferred]
    chosen = None
    for key in candidates:
        if stage(key) and "video" in kinds[key]:
            if chosen is None:
                chosen = key
            if key == preferred or len(candidates) == 1 or inspect_frame(ready[key]):
                chosen = key
                break
    if chosen is None:
        raise Unavailable("No published classroom view could be decoded within the selected time range.")
    sound = audio_view or chosen
    if audio_view:
        if not stage(sound) or "audio" not in kinds[sound]:
            raise Unavailable("The selected audio view could not be read.")
    elif "audio" not in kinds[chosen]:
        sound = next((k for k in order if stage(k) and "audio" in kinds[k]), None)
        if sound is None:
            raise Unavailable("The released views have no decodable audio in this clip.")
    return chosen, sound, {k: value for k,value in ready.items() if value}

def make_clip(streams, camera, audio_view, start, seconds, dest):
    duration, kinds = probe(streams[camera])
    if "video" not in kinds or start >= duration:
        raise ValueError("The selected camera has no video or the start is beyond the recording.")
    if audio_view and audio_view not in streams:
        raise ValueError("Unknown audio view.")
    sound = audio_view or camera
    if not audio_view and "audio" not in kinds:
        sound = next((key for key in streams if key != camera and "audio" in probe(streams[key])[1]), None)
    if sound is None:
        raise Unavailable("No audio stream was found for the selected recording.")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), *streams[camera]]
    if sound != camera:
        command += ["-ss", str(start), *streams[sound]]
    length = min(seconds, duration - start) if seconds else duration - start
    command += ["-t", str(length), "-map", "0:v:0", "-map", f"{int(sound != camera)}:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "17",
                "-c:a", "aac", "-threads", "2", "-y", str(dest)]
    run = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         timeout=max(120, int(length * 3 + 90)))
    if run.returncode:
        raise Unavailable("The camera/audio clip could not be decoded.")
    decoded, _ = probe(["-i", str(dest)])
    if decoded < length - max(1, length * 0.01):
        raise Unavailable("The recorded clip ended early.")
    return min(decoded, length)
