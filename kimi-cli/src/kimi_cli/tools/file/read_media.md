Read a PNG/JPEG/WebP/GIF file and return the image itself. Requires a model that accepts image input. Max size: ${MAX_MEDIA_MEGABYTES}MB.

Tips:
- A <system> tag gives mime type, byte size, original pixel dimensions, and delivery mode (untouched, downsampled, cropped, native). Report coordinates against the original size, never the displayed copy. After generating or editing media, read the result back before continuing.
- Images are downsampled by default (blurs fine detail). When the tag reports downsampling, re-read with region (original-image pixels) for a full-fidelity crop, or full_resolution=true when the whole file fits the per-image byte limit; re-reading without these repeats the same image.
- If compression cannot safely fit model limits, the tool errors and sends nothing: resize via ${SHELL_TOOL} or an image tool, then read the copy — do not retry the unchanged file.
- Images and video only. Use read for text files, glob for pattern search.

Capabilities
{% if "image_in" in capabilities and "video_in" in capabilities %}
- This tool supports image and video files for the current model.
{% elif "image_in" in capabilities %}
- This tool supports image files for the current model; video is not supported.
{% elif "video_in" in capabilities %}
- This tool supports video files for the current model; images are not supported.
{% else %}
- The current model supports neither image nor video input.
{% endif %}
