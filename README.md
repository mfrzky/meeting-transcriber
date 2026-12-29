# Meeting Transcriber

Desktop app (Windows) that records a meeting and turns it into a transcript on your own PC.

- Records the microphone and the speaker output (WASAPI loopback) as separate tracks, so lines are labelled by who is speaking
- Removes echo: mic segments that only repeat what came out of the speaker
- Transcribes with faster-whisper (`small` or `medium`, CPU). The model is downloaded once
- Can also transcribe an existing audio or video file (without speaker labels)

## Run
Run `run.bat`. Transcripts are saved in the `Rekaman/` folder.

The interface is in Indonesian. Tell participants before you record a meeting.
