# Fudan iCourse Blackboard

Read handwritten mathematics on the physical board behind the instructor and transcribe the classroom audio. The tool locates board panels in each sampled camera frame, crops them at their native resolution, and asks a vision model to return LaTeX. Projected slides and screen shares are excluded from the recognition prompt. The audio is transcribed locally with SenseVoice and Silero VAD.

## Run on GitHub

1. Open [Blackboard Recognition in the subscriber repository](https://github.com/Jaric-zhang/Fudan_iCourse_Subscriber/actions/workflows/blackboard.yml) and choose **Run workflow**. The existing repository holds the iCourse login configuration.
2. Leave the course and lecture fields empty to use the first configured course with a released recording, newest lecture first. Enter a particular course or lecture ID to choose another. The start, duration and sampling interval are in seconds. Try a 60-second passage with a 20-second interval before processing an entire lecture.
3. The job summary reports the number of speech segments, board samples and formula observations. Download the **blackboard-notes** artifact and unzip the outer GitHub archive to obtain **blackboard-notes.zip.enc**.

The caller runs a pinned version of this action and supplies the existing STUID, UISPSW, UIS_TOTP_SECRET, COURSE_IDS and DASHSCOPE_API_KEY settings. Login is performed against the ordinary released playback interface. The selected classroom images are sent to the subscriber's ModelScope endpoint. Login credentials, audio and notes are not sent to the vision model.

## Read the results

With Python 3.12 and Git, clone this project and the small set of pinned subscriber libraries. The following commands use Bash. On PowerShell set `$env:PYTHONPATH = (Resolve-Path .subscriber).Path` instead of using `export`.

```bash
git clone https://github.com/Jaric-zhang/Fudan_iCourse_Blackboard.git
cd Fudan_iCourse_Blackboard
git clone --filter=blob:none --sparse https://github.com/Jaric-zhang/Fudan_iCourse_Subscriber.git .subscriber
git -C .subscriber sparse-checkout set src
git -C .subscriber checkout dd64b8c6d562c1991ff4e1dbe2fe270326e0c9dd
export PYTHONPATH="$PWD/.subscriber"
python -m pip install pycryptodome
python -m blackboard.unlock /path/to/blackboard-notes.zip.enc
```

Enter the student ID and the UIS password that were in effect during the run. The command writes a ZIP containing:

- **report.md** with timestamped LaTeX, teacher audio transcripts, and links to the corresponding board crops.
- **boards/** with the sampled board regions for checking signs, subscripts and obscured handwriting.
- **speech.srt** with subtitles placed on the original recording timeline.
- **timeline.json** with millisecond offsets, panel coordinates, machine uncertainty flags, and indices linking each visual sample to overlapping speech.

Blank boards, unreadable writing and frames with no detected board have distinct outcomes. Formula counts are observations across samples; a formula still visible later may appear again. Speech recognition transcribes audible classroom voices and does not identify individual speakers.

## Local recognition

Install FFmpeg and FFprobe, use the same subscriber checkout and Python path as above, then install `requirements.txt`. Prepare the SenseVoice model directory and `silero_vad.onnx` as shown in [the action's model setup](action.yml), or point `ASR_MODEL_DIR` and `SILERO_VAD_PATH` at your local copies. Set `DASHSCOPE_API_KEY` to your ModelScope token for board recognition.

```bash
python -m pip install -r requirements.txt
python -m blackboard.cli --video lecture.mp4 --start 300 --seconds 60 --interval 20 --out results/sample
```

For released iCourse playback, set `StuId`, `UISPsw`, and your usual `UIS_TOTP_SECRET` and pass `--course COURSE_ID` instead of `--video`. Use `--lecture LECTURE_ID` to select one session. When several views are present, the program favors teacher or classroom labels, then checks ambiguous camera views for a physical board. A synchronized alternate audio view is used if the camera has no sound. You can override the choice with `--camera` and `--audio-view`.

For a fixed split-screen layout, `--roi 50,120,700,750` selects the board rectangle using left, top, right, bottom on a scale of 0 to 1000. An empty ROI enables automatic localization. The default `--model auto` selects a supported vision model from the live ModelScope catalog. Pass an explicit model ID to override it. The chosen model ID is saved in the timeline. Shorter sampling intervals capture more board changes and use more model calls. Local results are written to a new output directory.

## Project lineage

This standalone companion uses the authentication and speech modules from [Jaric-zhang/Fudan_iCourse_Subscriber](https://github.com/Jaric-zhang/Fudan_iCourse_Subscriber), a fork of [LeafCreeper/Fudan_iCourse_Subscriber](https://github.com/LeafCreeper/Fudan_iCourse_Subscriber). The existing subscription schedule and slide-processing pipeline are independent of this manual board-recognition workflow.
