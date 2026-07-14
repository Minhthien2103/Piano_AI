import os
import subprocess

class OMRProcessor:
    def __init__(self, output_dir="data/raw_musicxml"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def process_image(self, image_path: str) -> str:
        """
        Runs oemer on the given image path and returns the path to the generated MusicXML file.
        """
        try:
            # oemer uses the command `oemer <image_path>`
            result = subprocess.run(["oemer", image_path], capture_output=True, text=True, check=True)
            
            # Oemer typically saves the output in the same directory as the input image with .musicxml extension.
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            expected_output_path = os.path.join(os.path.dirname(image_path), f"{base_name}.musicxml")
            
            # If it's saved in the current working directory instead
            fallback_path = f"{base_name}.musicxml"
            
            if os.path.exists(expected_output_path):
                final_path = os.path.join(self.output_dir, f"{base_name}.musicxml")
                # Move the generated file to our standardized raw_musicxml directory
                os.replace(expected_output_path, final_path)
                return final_path
            elif os.path.exists(fallback_path):
                final_path = os.path.join(self.output_dir, f"{base_name}.musicxml")
                os.replace(fallback_path, final_path)
                return final_path
            else:
                raise FileNotFoundError(f"OMR processing completed but output MusicXML file was not found. Oemer output: {result.stdout}")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"oemer processing failed: {e.stderr}")
