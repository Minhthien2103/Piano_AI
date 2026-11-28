import os
import glob
import subprocess
import zipfile
import shutil
import xml.etree.ElementTree as ET

class AudiverisRunner:
    def __init__(self, output_dir="data/piano_sheet/raw_musicxml"):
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
            
            flat_mvt1 = os.path.join(out_dir, f"{base_name}.mvt1.mxl")
            flat_mvt1_xml = os.path.join(out_dir, f"{base_name}.mvt1.xml")
            
            # Check for multiple movements first
            mvt_mxl_files = sorted(glob.glob(os.path.join(out_dir, f"{base_name}.mvt*.mxl")))
            mvt_xml_files = sorted(glob.glob(os.path.join(out_dir, f"{base_name}.mvt*.xml")))
            mvt_files = mvt_mxl_files if mvt_mxl_files else mvt_xml_files
            
            if len(mvt_files) > 1:
                # Merge multiple movements using music21
                import music21
                final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
                
                # Parse first movement as base
                combined = music21.converter.parse(mvt_files[0])
                for mvt_file in mvt_files[1:]:
                    mvt_score = music21.converter.parse(mvt_file)
                    for i, part in enumerate(mvt_score.parts):
                        if i < len(combined.parts):
                            combined_part = combined.parts[i]
                            # Append all measures from this part
                            for m in part.getElementsByClass('Measure'):
                                combined_part.append(m)
                                
                combined.write('musicxml', fp=final_path)
                self._cleanup_temp_files(out_dir, base_name)
                return final_path
            
            if os.path.exists(flat_mxl):
                final_path = self._extract_mxl(flat_mxl, out_dir, base_name)
                self._cleanup_temp_files(out_dir, base_name)
                return final_path
            elif os.path.exists(flat_xml):
                final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
                os.replace(flat_xml, final_path)
                self._cleanup_temp_files(out_dir, base_name)
                return final_path
            elif len(mvt_files) == 1:
                if mvt_files[0].endswith('.mxl'):
                    final_path = self._extract_mxl(mvt_files[0], out_dir, base_name)
                else:
                    final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
                    os.replace(mvt_files[0], final_path)
                self._cleanup_temp_files(out_dir, base_name)
                return final_path
            elif os.path.exists(sub_mxl):
                final_path = self._extract_mxl(sub_mxl, out_dir, base_name)
                self._cleanup_temp_files(out_dir, base_name)
                # Cleanup the empty subfolder if it exists
                if os.path.exists(os.path.join(out_dir, base_name)):
                    shutil.rmtree(os.path.join(out_dir, base_name), ignore_errors=True)
                return final_path
            elif os.path.exists(sub_xml):
                final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
                os.replace(sub_xml, final_path)
                self._cleanup_temp_files(out_dir, base_name)
                if os.path.exists(os.path.join(out_dir, base_name)):
                    shutil.rmtree(os.path.join(out_dir, base_name), ignore_errors=True)
                return final_path
            else:
                raise FileNotFoundError(f"Audiveris completed but expected MusicXML was not found.\nLogs: {result.stdout}")
                
        except subprocess.CalledProcessError as e:
            self._cleanup_temp_files(out_dir, base_name)  # clean up even on failure
            raise RuntimeError(f"Audiveris processing failed. Did you restart your terminal after installing?\nError output: {e.stderr}\n{e.stdout}")

    def _cleanup_temp_files(self, out_dir: str, base_name: str):
        """Remove .omr project files and .log files left behind by Audiveris."""
        # Include timestamp-suffixed .log files that Audiveris generates (e.g. name-20260728T1404.log)
        for pattern in [f"{base_name}.omr", f"{base_name}*.log", f"{base_name}*.mxl", f"{base_name}-*.log"]:
            for f in glob.glob(os.path.join(out_dir, pattern)):
                try:
                    os.remove(f)
                except OSError:
                    pass

    def _extract_mxl(self, mxl_path: str, out_dir: str, base_name: str) -> str:
        """Extracts the underlying .xml from an .mxl zip archive and renames it to _audiveris.musicxml"""
        dest_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
        
        try:
            with zipfile.ZipFile(mxl_path, 'r') as zip_ref:
                # Typically, META-INF/container.xml tells us where the rootfile is.
                # However, for Audiveris, there's usually exactly one .xml file in the root that isn't container.xml
                xml_files = [f for f in zip_ref.namelist() if f.endswith('.xml') and not f.startswith('META-INF')]
                
                if xml_files:
                    target_file = xml_files[0]
                    with zip_ref.open(target_file) as source, open(dest_path, "wb") as target:
                        shutil.copyfileobj(source, target)
                    return dest_path
                else:
                    raise FileNotFoundError("Could not find a valid .xml file inside the .mxl archive.")
        except zipfile.BadZipFile:
            raise RuntimeError(f"{mxl_path} is not a valid zip file.")

if __name__ == "__main__":
    import time
    
    TEST_INPUT_PDF = "data/piano_sheet/pdf/River-flows-in-you.pdf"
    
    print(f"--- Testing AudiverisRunner on {TEST_INPUT_PDF} ---")
    start = time.time()
    
    runner = AudiverisRunner(output_dir="data/piano_sheet/raw_musicxml")
    try:
        output_file = runner.process_image(TEST_INPUT_PDF)
        print(f"Success! Time taken: {time.time() - start:.2f} seconds")
        print(f"Output saved to: {output_file}")
    except Exception as e:
        print(f"Failed: {e}")
