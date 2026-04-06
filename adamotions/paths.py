from pathlib import Path

class PathMixin:

    def _init_paths(self):
        self.subject_dir = (
            self.study_root / "Data_Reduced" / "Subjects" /
            self.subject / self.case
        )

        self.geom_dir = self.subject_dir / "model_inputs" / "Geometries"
        self.motion_dir = self.subject_dir / "model_inputs" / "Motions"
        self.transforms_dir = self.subject_dir / "model_inputs" / "Transformations"
        self.bin_dir = self.subject_dir / "bin_models"
        self.output_dir = self.subject_dir / "model_outputs"

        self.BONES = ['Fem','Tib','Pat']
        self.MARKERS = (
            ['F1','F2','F3','F4'] +
            ['T1','T2','T3','T4'] +
            ['P1','P2','P3','P4']
        )