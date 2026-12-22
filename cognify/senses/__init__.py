"""cognify.senses — native media senses: hearing and watching raw signals.

Round 9 mirror of the C# Cognify.Senses namespace: the mind hears real
waveforms (WAV parsed directly, spectral tokens — never transcribed) and
watches real videos (frames streamed in memory via .rawvid or the ffmpeg
pipe — never cut into frame image files), binding both to captions through
trained MediaSenseBook entries (``#sound file = caption`` /
``#video file = caption``).
"""

from cognify.senses.audio_signal import ClipSignature as AudioClipSignature
from cognify.senses.media_book import MediaSenseBook

from cognify.senses.visual_signal import ClipSignature as VisualClipSignature

__all__ = [
    "AudioClipSignature",
    "MediaSenseBook",
    "VideoSources",
    "VisualClipSignature",
]
