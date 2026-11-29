"""
Ajdp --- :mod:`adjp.analysis.Ajdp`
===========================================================

This module contains the :class:`Ajdp` class.

"""
from typing import Union, TYPE_CHECKING, Optional

from MDAanlysis.transformations import unwrap, NoJump
from MDAnalysis.analysis.base import AnalysisBase
import numpy as np
import scipy.signal as signal
from derivative import dxdt
from scipy.ndimage import uniform_filter1d

if TYPE_CHECKING:
    from MDAnalysis.core.universe import Universe, AtomGroup


class Ajdp(AnalysisBase):
    """Ajdp class.

    This class is used to perform analysis on a trajectory.
    Ajdp stands for the angular jump detection protocol, the protocol works on a time series of fixed bodied vectors.
    The times series is first filted using a low-pass digitial butterworth filter and then smoothed using a rolling mean.
    Then using a finite differentiation method the time evolution of the dervitive of the vector is found.
    The cross product of the derivetive and the vector is taken and the vector noraml is found.
    The dot product of the normal and normal of the next time step is found and dived by the magnitude of vector normal and the magnitude of the noraml of the the nextime step, this is represeentitive of the cosine of the angle between adjecent vector normals in the timeseries.
    The cosine of the angle is the taken from 1 this produces the time signals where the the plane of rotation of the vector of intrest changes, this is what an anular swing is defines as.
    The adjacent signal are taken to be the start and end point of the angular swing and the swing th swings are then cointed the duration and magnitude are also counted.
    This data is taken for each individual moleule and then aggragated.

    It collects the time evolution of a fixed body vector.
    These fixed bodied vectors are defined by finding the displacment vector between to atoms with in a residual
    or by finding the vector noramal of two displacement vector that share a common point (norm_vector_mode).
    For the standard displacment vetor between two atoms the vector goes from the positon of 'atom1' to that of 'atom2'.
    For vectot normal of 2 diplacment vectors that share a common point three atom type arguments are required ('atom1','atom2' and 'atom3').
    The function finds the displacement vector from 'atom1' to 'atom2' and from 'atom1' to 'atom3', so these two vector share an origin and therfore difine a plane.
    The cross product of these to vector is then taken and the vector noramal to the plane defined by the two vectors is found. 

    Parameters
    ----------
    universe_or_atomgroup: Universe or AtomGroup
        Universe or group of atoms to apply this analysis to.
        If a trajectory is associated with the atoms,
        then the computation iterates over the trajectory.
    select: str
        Selection string for atoms to extract from the input Universe or
        AtomGroup

    Attributes
    ----------
    universe: :class:`~MDAnalysis.core.universe.Universe`
        The universe to which this analysis is applied
    atomgroup: :class:`~MDAnalysis.core.groups.AtomGroup`
        The atoms to which this analysis is applied
    results: :class:`~MDAnalysis.analysis.base.Results`
        results of calculation are stored here, after calling
        :meth:`Ajdp.run`
    start: Optional[int]
        The first frame of the trajectory used to compute the analysis
    stop: Optional[int]
        The frame to stop at for the analysis
    step: Optional[int]
        Number of frames to skip between each analyzed frame
    n_frames: int
        Number of frames analysed in the trajectory
    times: numpy.ndarray
        array of Timestep times. Only exists after calling
        :meth:`Ajdp.run`
    frames: numpy.ndarray
        array of Timestep frame indices. Only exists after calling
        :meth:`Ajdp.run`
    """

    def __init__(
        self,
        universe_or_atomgroup: Union["Universe", "AtomGroup"],
        atom1 : str,
        atom2 : str,
        cut_off_freq = int,
        window_size = int,
        dt = int,
        select: str = "all",
        atom3 : Optional[str] = None,
        norm_vector_mode : bool = False,
        **kwargs
    ):
        if norm_vector_mode and atom3 is None:
            raise ValueError('norm_vector_mode=True so atom 3 is required.')
        if atom3 is not None and not norm_vector_mode : 
            raise ValueError('atom3 was given but norm_vector_mode=False, so set it to True')
    
        # the below line must be kept to initialize the AnalysisBase class!
        super().__init__(universe_or_atomgroup.trajectory, **kwargs)
        # after this you will be able to access `self.results`
        # `self.results` is a dictionary-like object
        # that can should used to store and retrieve results
        # See more at the MDAnalysis documentation:
        # https://docs.mdanalysis.org/stable/documentation_pages/analysis/base.html?highlight=results#MDAnalysis.analysis.base.Results

        self.universe = universe_or_atomgroup.universe
        self.atomgroup = universe_or_atomgroup.select_atoms(select)
        self.residues = self.atomgroup.residues

        self.group1 = self.atomgroup.selected(atom1)
        self.group2 = self.atomgroup.selected(atom2)
        self.group3 = self.atomgroup.selected(atom3)

        self.norm_vector_mode = norm_vector_mode

        self.cut_off_freq = cut_off_freq
        self.window_size = window_size
        self.dt = dt

    def _prepare(self):
        """Set things up before the analysis loop begins"""
        # This is an optional method that runs before
        # _single_frame loops over the trajectory.
        # It is useful for setting up results arrays
        # For example, below we create an array to store
        # the number of atoms with negative coordinates
        # in each frame.
        self.results.vectors = []


    def _single_frame(self):
        """Calculate data from a single frame of trajectory"""
        # This runs once for each frame of the trajectory
        # It can contain the main analysis method, or just collect data
        # so that analysis can be done over the aggregate data
        # in _conclude.

        # The trajectory positions update automatically
        self.residues.unwrap(compound='residue') # we rquired unwraped postion for this analysis as we are takeing vector between postions with in a residues which are able to straddle the periodic boundary.
        if not self.norm_vector_mode : # When the norm vector mode is fales
            self.vector = self.group2.postions - self.group1.postions # The vector that is analysed is the vector form atom 1 to atom 2
            self.results.vectors.append(self.vector)
        if self.norm_vector_mode:
            self.vector1 = self.group2 - self.group1
            self.vector2 = self.group3 - self.group1
            self.vector_norm = np.cross(self.vector1, self.vector2)
            self.results.vectors.append(self.norm_vector)
        # You can access the frame number using self._frame_index 
    
    def filter_vector_timeseries(self, vector_timeseries):
        '''
        filters the time evolution with a low pass digital butter-worth filter.
        The futhers filters with a rolling rolling mean using the nearest point.

        Paramters : 
        vector time evolution -
        cutt off frequencey - this is the point at which the gain drops to 1/sqrt(2) that of the passband.
        dt - time step of the digital system 
        window_size - the number of frames used for the rolling mean pass.

        Output : 
        V_filt - returns the time evolution of the filted vector 
        '''
        b, a = signal.butter(2, self.cut_off_freq, btype='low', analog=False, fs=1/self.dt)
        v_filt = signal.filtfilt(b, a, vector_timeseries)
        v_filt = uniform_filter1d(v_filt, size=self.window_size, mode='nearest')
        self.v_filt

    def gen_q(self, vector_timeseries, timeseries):
        '''
        Gives time evolution of cosine the angle bettwen the vector and its vector noraml of the filted vector tiem seires.

        Paramters :
        ector_time_evolution - The time evolution of vector.

        Outputs :
        q - returns the time evolution of the cosine angle between the vector and its vector noraml.   
        '''

        v_filt = self.v_filt
        dv_dt = dxdt(vector_timeseries, timeseries, kind='finite_difference', k=1)

        n = np.cross(v_filt,  dv_dt, axis=1)

        q = []
        for t in range(len(n)):
            if t == len(n)-1:
                q.append(np.nan)
                break
            nn = np.dot(n[t], n[t+1])
            n1 = np.linalg.norm(n[t])
            n2 = np.linalg.norm(n[t+1])
            denom = n1 * n2
            fraction = nn / denom
            q_t = 1 - fraction
            q.append(q_t)
        self.q

    def gather_swing_data(self):
        pk, _ = signal.find_peaks(self.q)        # start/end points
        swings = []
        for i0, i1 in zip(pk[:-1], pk[1:]):
            cosang = np.dot(self.v_filt[i0], self.v_filt[i1]) / (np.linalg.norm(self.v_filt[i0]) * np.linalg.norm(self.v_filt[i1]))
            swings.append(dict(
                t_start  = i0 * self.dt,                      # fs
                duration = (i1 - i0) * self.dt,               # fs (between q peaks)
                angle    = np.degrees(np.arccos(np.clip(cosang, -1, 1)))  # unfiltered v
            ))

    def _conclude(self):
        """Calculate the final results of the analysis"""
        # This is an optional method that runs after
        # _single_frame loops over the trajectory.
        # It is useful for calculating the final results
        # of the analysis.

                        ##### example block #####
        ##### For example, below we determine the
        ##### which atoms always have negative coordinates.
        #####self.results.always_negative = self.results.is_negative.all(axis=0)
        #####always_negative_atoms = self.atomgroup[self.results.always_negative]
        #####self.results.always_negative_atoms = always_negative_atoms
        #####self.results.always_negative_atom_names = always_negative_atoms.names
        ####
        ##### results don't have to be arrays -- they can be any value, e.g. floats
        #####self.results.n_negative_atoms = self.results.is_negative.sum(axis=1)
        #####self.results.mean_negative_atoms = self.results.n_negative_atoms.mean()
