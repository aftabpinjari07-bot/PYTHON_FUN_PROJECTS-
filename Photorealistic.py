import annotationlib
from string.templatelib import Interpolation

# 1. Deferred Annotations (PEP 649/749) - No need for quotes or future imports
def process_image_metadata(metadata: dict[str, str]) -> "PhotoRecord":
    """
    Annotations are evaluated lazily. This improves performance.
    We can reference 'PhotoRecord' before it is defined.
    """
    return PhotoRecord(
        filename=metadata.get("name", "untitled.jpg"),
        camera=metadata.get("camera", "Unknown")
    )

class PhotoRecord:
    def __init__(self, filename: str, camera: str):
        self.filename = filename
        self.camera = camera

# 2. Template Strings (t-strings, PEP 750) - Safe HTML generation
def render_photo_card(template) -> str:
    """
    Process a t-string to safely interpolate user data into HTML.
    This prevents XSS (Cross-Site Scripting) by escaping interpolated values.
    """
    parts = []
    for item in template:
        if isinstance(item, Interpolation):
            # Escape the interpolated value to prevent injection
            safe_value = str(item.value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            parts.append(safe_value)
        else:
            parts.append(item)
    return "".join(parts)

# Example usage
if __name__ == "__main__":
    # Simulate metadata from a photo
    raw_meta = {"name": "sunset_beach.jpg", "camera": "Sony A7III"}
    
    # Use the deferred annotation function
    photo = process_image_metadata(raw_meta)
    
    # Use a t-string for safe rendering (Notice the 't' prefix instead of 'f')
    html_output = render_photo_card(
        t'<div class="photo-card"><h3>{photo.filename}</h3><p>Shot on: {photo.camera}</p></div>'
    )
    
    print(html_output)