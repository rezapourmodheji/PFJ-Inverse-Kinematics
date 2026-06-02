import pandas as pd
import matplotlib.pyplot as plt

class MotionsMixin:
    
    # ------------------------------------------------
    # ----------------- Create Motions ---------------
    # ------------------------------------------------
    def create_motions(self,check_motion=True):
        # ────────────────────────────────
        header = {}
        data_start_line = None
        lines = []

        trc_files = list(self.motion_dir.glob("*.trc"))
        trc_file = self.motion_dir / trc_files[0] if trc_files else None
        print(f"Found {len(trc_files)} .trc files in {self.motion_dir}")
        print("Files:", [f.name for f in trc_files])
        
        # --------- Header -----------------
        with open(trc_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                line = line.rstrip('\n\r')  # remove trailing newline
                lines.append(line)
                
                # Skip empty lines
                if not line.strip():
                    continue
                    
                # Look for known .trc header keywords
                if 'DataRate' in line or 'CameraRate' in line:
                    if '=' in line:
                        key, value = line.split('=', 1)
                        header[key.strip()] = value.strip()
                    else:
                        print(f"Skipping line without = : {line}")
                    
                elif line.startswith('Frame#'):
                    # This is usually the column header line
                    columns = line.split()
                    data_markername_line = i # Starts with Frame#
                    data_start_line = i + 1   # The line with X1 Y1 Z1 ...
                    data_numeric_line = i + 2 # This line is most likely empty but is
                                                # where the numeric data starts right after
                else:
                    continue
        
        marker_header = lines[data_markername_line].split()
        xyz_header = lines[data_start_line].split()
        header = []
        header.append(marker_header[0]); header.append(marker_header[1])
        for markername in marker_header[2:]:
            for xyz_name in ['X','Y','Z']:
                header.append(markername+'_' + xyz_name)
                
        
        
        # If we found the header row
        if data_start_line is not None:
            print(f"\nData starts at line {data_numeric_line + 1}")
            print("Columns: which are the Frame #, Time, and Marker Names", columns)
            
            # Now read the actual data lines
            data_lines = [] # They will be saved in as a list of strings of the data e.g. ['123.456',...]
            data_numeric = [] # They will be saved as numeric data e.g. [123.456,...]
            with open(trc_file, 'r', encoding='utf-8') as f:
                for _ in range(data_numeric_line): # Skipping the header lines
                    next(f) # next lines
                for line in f: # going over the lines that contant numeric data
                    if line.strip():
                        values = line.split()          # default: any whitespace
                        numeric_row = [float(x) for x in values] # Converting to numeric
                        if len(values) >= 2:           # at least Frame + Time
                            data_lines.append(values)
                            data_numeric.append(numeric_row)
            
            print(f"Read {len(data_lines)} data rows")
            print("Example first row:", data_lines[0] if data_lines else "No data")
        else:
            print("Could not find 'Frame #' header line")
        
        # ────────────────────────────────────────────────
        # data_numeric = list of lists of floats
        # marker_header = list like ['Frame#', 'Time', 'Marker1', 'Marker1', 'Marker1', 'Marker2', ...]
        # xyz_header    = list like ['Frame#', 'Time', 'X1', 'Y1', 'Z1', 'X2', 'Y2', 'Z2', ...]

        # Most Motion Analysis .trc files use this pattern:
        #   Line N-1:   Frame#  Time   MarkerA  MarkerA  MarkerA  MarkerB ...
        #   Line N:     Frame#  Time   X1       Y1       Z1       X2      Y2      Z2   ...

        # So we use xyz_header as column names (it's usually more useful)
        # num_columns = len(data_numeric[0])
        # Create DataFrame directly from your numeric data
        df = pd.DataFrame(
            data_numeric,
            columns = header   # trim if extra columns detected
        )
        df = df.drop('Frame#', axis=1)
        
        output_csv = str(self.motion_dir / f"{self.name}_markers.csv")
        df.to_csv(output_csv, index=False)
        self.mocap_data = df

        if check_motion:
            # Check if the motion file exists and is valid
            # Plotting some data
            # Which markers do you want to plot?
            markers_to_plot = ['F1', 'F2', 'F3', 'F4', 'T1', 'DISP']   # ← change this list

            # Create a figure with 6 subplots (3 rows × 2 columns)
            fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(12, 8), sharex=True)

            # Flatten the 2D array of axes for easier iteration
            axes = axes.flatten()

            # Plot each marker in its own subplot
            for i, marker in enumerate(markers_to_plot):
                if f'{marker}_X' not in df.columns:
                    print(f"Warning: Marker {marker} not found in DataFrame")
                    continue
                
                ax = axes[i]
                
                ax.plot(df['Time'], df[f'{marker}_X'], label=f'{marker}_X', color='blue', lw=1.2)
                ax.plot(df['Time'], df[f'{marker}_Y'], label=f'{marker}_Y', color='green', lw=1.2)
                ax.plot(df['Time'], df[f'{marker}_Z'], label=f'{marker}_Z', color='red',   lw=1.2)
                
                ax.set_title(f'Marker: {marker}')
                ax.set_ylabel('Position (mm)')
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.legend(loc='upper right', fontsize=9)

            # Only show x-label on the bottom row
            for ax in axes[-2:]:
                ax.set_xlabel('Time (seconds)')

            # Adjust layout and add a main title
            fig.suptitle(f'Six Markers – X, Y, Z Coordinates vs Time\n({trc_files[0]}.trc)', fontsize=14)
            plt.tight_layout(rect=[0, 0, 1, 0.96])  # make room for suptitle
            plt.show()