from pathlib import Path
from .paths import PathMixin
from .adams_runner import AdamsRunnerMixin
from .bones import BonesMixin
from .markers import MarkersMixin
from .motions import MotionsMixin
from .measures import MeasuresMixin
from .simulation import SimulationsMixin
from .postprocess import PostProcessMixin
from .extforces import ExternalForcesMixin
from .processload import ProcessLoadMixin
# from .visualization import VisualizationMixin


class Adamotions(PathMixin,
                AdamsRunnerMixin,
                BonesMixin,
                MarkersMixin,
                MotionsMixin,
                MeasuresMixin,
                ExternalForcesMixin,
                SimulationsMixin,
                PostProcessMixin,
                ProcessLoadMixin,
                ):

    def __init__(self, subject, case, side, study_root, adams_mdi):
        self.subject = subject
        self.case = case
        self.side = side
        self.model_name = subject + "_" + case

        self.study_root = Path(study_root)
        self.adams_mdi = Path(adams_mdi)

        # Derived paths
        self.subject_dir = self.study_root / "Data_Reduced" / "Subjects" / subject / case
        self.landmarks_dir  = self.study_root / "Data_Raw" / "Subjects" / subject /  "CT-Data" / "Geometries"
        self.cmd_dir        = self.subject_dir / "Macros and CMD"
        self.geom_dir       = self.subject_dir / "model_inputs" / "Geometries"
        self.motion_dir     = self.subject_dir / "model_inputs" / "Motions"
        self.bin_dir        = self.subject_dir / "bin_models"
        self.transforms_dir = self.subject_dir / "model_inputs" / "Transformations"
        self.output_dir     = self.subject_dir / "model_outputs"
        self.load_dir       = self.subject_dir / "model_inputs" / "MTS"
        

        
        # !!! The order has to be Fem, Tib, Pat or F-T-P !!!
        self.BONES = ['Fem','Tib','Pat']
        self.MARKERS = ['F1','F2','F3','F4'] + ['T1','T2','T3','T4'] + ['P1','P2','P3','P4']