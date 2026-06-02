import pandas as pd
class SimulationsMixin:
    def create_simulation(self):
        cmd_file = self.cmd_path("05_create_simulation")
        with open(cmd_file, "w", encoding="utf-8") as fid:
            self._write_create_simulation(fid)
        self.run_adams(cmd_file)

    def _write_create_simulation(self, fid):
        mocap_csv = self.motion_dir / f"{self.name}_markers.csv"
        self.mocap_data = pd.read_csv(mocap_csv)
        
        # Read binary model
        input_bin_name = f"{self.subject}_C3"
        fid.write(f'file bin read file="{self.bin_dir}/{input_bin_name}.bin" \n!\n!\n')

        # Simulation
        fid.write('! ----- Inverse Kinematics Simulation ----- !\n')
        totalTime = self.mocap_data['Time'].values[-1]
        print(f"Total simulation time: {totalTime:.2f} seconds")
        # fid.write(f'simulation single_run transient type=dynamic initial_static=no duration={totalTime} step_size=0.01\n!\n')
        fid.write(f'simulation single_run transient type=dynamic initial_static=no duration={totalTime} number_of_steps = 2000\n!\n')

        
        # Export Analysis
        xvar = ['AlphaTib', 'BetaTib', 'GammaTib', 'q1Tib', 'q2Tib', 'q3Tib', 'AlphaPat', 'BetaPat', 'GammaPat', 'q1Pat', 'q2Pat', 'q3Pat',
                'measure_test_1', 'measure_test_2', 'measure_test_3', 'measure_test_4',
                'TwrtF11', 'TwrtF12', 'TwrtF13', 'TwrtF21', 'TwrtF22', 'TwrtF23', 'TwrtF31', 'TwrtF32', 'TwrtF33']
        fid.write('! ----- Export Analysis ----- !\n')
        fid.write('xy_plot template modify plot=.plot_1 auto_title=yes auto_subtitle=yes auto_date=yes auto_analysis_name=yes table=no\n')
        fid.write('xy_plot template clear plot=.plot_1\n')
        for kvar in range(len(xvar)):
            fid.write(f'xy_plot curve create curve=.plot_1.curve_{kvar+1} \
                      create_page=no calculate_axis_limits=no dmeasure=.{self.model_name}.{xvar[kvar]} \
                      run=.{self.model_name}.Last_Run auto_axis=UNITS\n')
        fid.write('xy_plot template calculate_axis_limits plot_name=.plot_1\n')
        fid.write('file table write  &\n')
        fid.write(f'file_name = "{self.output_dir}/{self.model_name}" &\n')
        fid.write('plot_name = .plot_1 &\n')
        fid.write('format = spreadsheet\n!\n')

        fid.write('! ----- Save the binary model ----- !\n')
        output_bin_name = f"{self.subject}_C4"
        fid.write(f'file bin write file="{self.bin_dir}/{output_bin_name}.bin" \n!\n!\n')
        fid.write('!\n')