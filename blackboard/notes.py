import json


def timestamp(ms, *, srt=False):
    seconds, fraction = divmod(ms, 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    base = f"{hours:02}:{minute:02}:{sec:02}"
    return f"{base},{fraction:03}" if srt else base


def save_notes(out, meta, events, speech, end_ms):
    for i, event in enumerate(events):
        stop = events[i + 1]["time_ms"] if i + 1 < len(events) else end_ms
        event["speech_ids"] = [j for j, seg in enumerate(speech)
                               if seg["start_ms"] < stop and seg["end_ms"] > event["time_ms"]]
    data = {"version": 1, "recording": meta, "end_ms": end_ms, "samples": events, "speech": speech}
    (out / "timeline.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    subtitles = [f"{n}\n{timestamp(s['start_ms'], srt=True)} --> {timestamp(s['end_ms'], srt=True)}\n{s['text']}\n"
                 for n, s in enumerate(speech, 1)]
    (out / "speech.srt").write_text("\n".join(subtitles), encoding="utf-8")
    lines = ["# 黑板与课堂语音", "", "时间对应原录播。板书为采样时刻的可见内容，语音按与相邻采样区间的重叠列出。", ""]
    for event in events:
        lines.extend(["## " + timestamp(event["time_ms"]), ""])
        if event.get("vision_error"):
            lines.append("此采样的视觉识别失败；本段语音仍可核对。")
        elif not event["panels"]:
            lines.append("画面中未识别到实体黑板。")
        for panel in event["panels"]:
            lines.append(f"[核对板书原图]({panel['image']})")
            if panel["status"] == "unreadable":
                lines.append("板书受遮挡或字迹难辨。")
            if panel["status"] == "blank":
                lines.append("板上未见可辨公式。")
            for item in panel["formulas"]:
                if item["uncertain"]:
                    lines.append("此式有不确定字符，请核对原图。")
                lines.extend(["", "$$", item["latex"], "$$", ""])
        lines.extend(["", "**课堂语音**", ""])
        for j in event["speech_ids"]:
            seg = speech[j]
            lines.append(f"- {timestamp(seg['start_ms'])}–{timestamp(seg['end_ms'])}　{seg['text']}")
        if not event["speech_ids"]:
            lines.append("该区间未检测到语音。")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
