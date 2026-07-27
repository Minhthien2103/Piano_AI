import os
import glob
import subprocess

class AudiverisRunner:
    def __init__(self, output_dir="data/raw_musicxml"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def process_image(self, image_path: str) -> str:
        """
        Runs Audiveris in batch mode on the given image/PDF path 
        and returns the path to the generated MusicXML (.mxl) file.
        """
        # Ensure image path is absolute since Audiveris might run in a different working directory context
        image_path = os.path.abspath(image_path)
        out_dir = os.path.abspath(self.output_dir)
        
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # Handle Windows installation path
        audiveris_cmd = r"C:\Program Files\Audiveris\Audiveris.exe"
        if not os.path.exists(audiveris_cmd):
            audiveris_cmd = "Audiveris"
            
        try:
            # Audiveris command: Audiveris -batch -export <input> -output <outdir>
            # It creates a folder named `base_name` inside `out_dir`, containing `base_name.mxl`.
            result = subprocess.run(
                [audiveris_cmd, "-batch", "-export", image_path, "-output", out_dir],
                capture_output=True,
                text=True,
                check=True
            )
            
            # Audiveris saves the .mxl directly in out_dir (not in a subfolder)
            flat_mxl = os.path.join(out_dir, f"{base_name}.mxl")
            flat_xml = os.path.join(out_dir, f"{base_name}.xml")
            # Some versions may use a subfolder
            sub_mxl = os.path.join(out_dir, base_name, f"{base_name}.mxl")
            sub_xml = os.path.join(out_dir, base_name, f"{base_name}.xml")
            
            if os.path.exists(flat_mxl):
                self._cleanup_temp_files(out_dir, base_name)
                return flat_mxl
            elif os.path.exists(flat_xml):
                self._cleanup_temp_files(out_dir, base_name)
                return flat_xml
            elif os.path.exists(sub_mxl):
                final_path = os.path.join(out_dir, f"{base_name}.mxl")
                os.replace(sub_mxl, final_path)
                self._cleanup_temp_files(out_dir, base_name)
                return final_path
            elif os.path.exists(sub_xml):
                final_path = os.path.join(out_dir, f"{base_name}.xml")
                os.replace(sub_xml, final_path)
                self._cleanup_temp_files(out_dir, base_name)
                return final_path
            else:
                raise FileNotFoundError(f"Audiveris completed but expected MusicXML was not found.\nLogs: {result.stdout}")
                
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Audiveris processing failed. Did you restart your terminal after installing?\nError output: {e.stderr}\n{e.stdout}")

    def _cleanup_temp_files(self, out_dir: str, base_name: str):
        """Remove .omr project files and .log files left behind by Audiveris."""
        for pattern in [f"{base_name}.omr", f"{base_name}*.log"]:
            for f in glob.glob(os.path.join(out_dir, pattern)):
                try:
                    os.remove(f)
                except OSError:
                    pass
