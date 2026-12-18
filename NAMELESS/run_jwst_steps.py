#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct  1 14:04:24 2025

@author: coulombe
"""


from jwst.pipeline import calwebb_detector1
from jwst.pipeline import calwebb_spec2
from jwst import datamodels

from jwst.flatfield import FlatFieldStep

import numpy as np
from scipy import interpolate
from scipy.ndimage import median_filter

import pdb

#%%

# ====== Stage 1 steps ======

def run_stage1(self,settings,prep_settings,cst_settings):

    results_rp_list = []

    for i,seg in enumerate(self.segs):
        uncal_file = self.obs_dir+'/'+self.obs_handle+'-seg'+seg+'_nis_uncal.fits'
        
        # can add option to save intermediate steps at some point, also to override reference fils
        
        # group scale step
        results = calwebb_detector1.group_scale_step.GroupScaleStep.call(uncal_file,
                                                                         output_dir=self.s1_red_dir,
                                                                         save_results=settings['save_gs'])
        self.s1_status['GS'] = True
        
        # data quality step
        results = calwebb_detector1.dq_init_step.DQInitStep.call(results,
                                                                 output_dir=self.s1_red_dir,
                                                                 save_results=settings['save_dq'])
        self.s1_status['DQ'] = True
        
        # saturation step
        results = calwebb_detector1.saturation_step.SaturationStep.call(results,
                                                                        output_dir=self.s1_red_dir,
                                                                        save_results=settings['save_sat'])
        self.s1_status['SAT'] = True
    
    
        # superbias subtraction step
        results = calwebb_detector1.superbias_step.SuperBiasStep.call(results,
                                                                      output_dir=self.s1_red_dir,
                                                                      save_results=settings['save_sb'])
        self.s1_status['SB'] = True
        
        # reference pixel correction step
        results = calwebb_detector1.refpix_step.RefPixStep.call(results,
                                                                output_dir=self.s1_red_dir,
                                                                save_results=settings['save_rp'])
        self.s1_status['RP'] = True

        results_rp_list.append(results)
        
    # 1/f correction at the group level
    # need to break the loop, run 1/f on all segments  at once, and continue the loop afterwards
    if settings['group_oneoverf']:
        results = self.group_oneoverf(settings,prep_settings,cst_settings,results_rp_list)
        
        
    for i,seg in enumerate(self.segs):
        results = results_rp_list[i]
        
        # linearity step
        results = calwebb_detector1.linearity_step.LinearityStep.call(results,
                                                                      output_dir=self.s1_red_dir,
                                                                      save_results=settings['save_lin'])
        self.s1_status['LIN'] = True
        
        # dark current step
        if not settings['skip_dc']:
            results = calwebb_detector1.dark_current_step.DarkCurrentStep.call(results,
                                                                               output_dir=self.s1_red_dir,
                                                                               save_results=settings['save_dc'])
            self.s1_status['DC'] = True
       
        # jump detection step
        if not settings['skip_jd']:
            results = calwebb_detector1.jump_step.JumpStep.call(results,
                                                                output_dir=self.s1_red_dir,
                                                                save_results=settings['save_jd'])
            self.s1_status['JD'] = True
        
        # ramp fitting step
        results = calwebb_detector1.ramp_fit_step.RampFitStep.call(results,
                                                                   output_dir=self.s1_red_dir,
                                                                   save_results=settings['save_rf'])
        self.s1_status['RF'] = True
        
        # gain scaling step
        if not settings['skip_gain']:
            results = calwebb_detector1.gain_scale.RampFitStep.call(results,
                                                                    output_dir=self.s1_red_dir,
                                                                    save_results=settings['save_gain'])
            self.s1_status['GAIN'] = True


# ====== Stage 2 steps ======        
    
def run_stage2(self,settings,s1_settings):
    
    for i,seg in enumerate(self.segs):
        #TODO: add option to start from gain scale file instead of ramp fit
        rampfit_file = self.s1_red_dir+'/'+self.obs_handle+'-seg'+seg+'_nis_1_rampfitstep.fits'
        
        # world coordinate system step
        result = calwebb_spec2.assign_wcs_step.AssignWcsStep.call(rampfit_file,
                                                                  output_dir=self.s2_red_dir,
                                                                  save_results=settings['save_wcs'])

        
        self.s2_status['WCS'] = True
        
        '''
        if s1_settings['group_oneoverf']:
            # modifying dq flags that were set to 0 for ramp fitting, and setting them to 2
            dq_mask = np.loadtxt(self.s1_red_dir+'/pixel_dq_mask.txt')
            result.dq[:,dq_mask==1] = 2
            
            # creating a modified flat reference file where we correct the bad pixel flat values
            if i==0:
                step = FlatFieldStep()
    
                # Ask CRDS for the flatfield reference file
                flat_file = step.get_reference_file(result, "flat")
                
                flat = datamodels.open(flat_file)
                
                flat_sci = np.copy(flat.data)
                
                inds_gp    = np.where((flat.dq==0)&(flat_sci!=0)) # indices of good pixels
                y_gp, x_gp = inds_gp
                z_gp       = flat_sci[inds_gp] # values of good pixels
                
                inds_bp    = np.where((flat.dq>0) | (flat_sci==0)) # indices of bad pixels
                y_bp, x_bp = inds_bp
                
                flat_sci[inds_bp] = interpolate.griddata((x_gp,y_gp),z_gp,(x_bp,y_bp),method='linear',fill_value=1.)
                
                outliers = flag_outliers(flat_sci,nsig=4)

                flat_sci_clean = np.copy(flat_sci)

                inds_gp    = np.where(outliers==0) # indices of good pixels
                y_gp, x_gp = inds_gp
                z_gp       = flat_sci[inds_gp] # values of good pixels

                inds_bp    = np.where(outliers==1) # indices of bad pixels
                y_bp, x_bp = inds_bp

                flat_sci_clean[inds_bp] = interpolate.griddata((x_gp,y_gp),z_gp,(x_bp,y_bp),method='linear',fill_value=1.)
                
                flat.dq *= 0
                
                flat.data = flat_sci_clean
                
                flat.save(self.s2_red_dir+'/modified_flat.fits')
            
            # flatfield step
            result = calwebb_spec2.flat_field_step.FlatFieldStep.call(result, 
                                                                      output_dir=self.s2_red_dir,
                                                                      user_supplied_flat=self.s2_red_dir+'/modified_flat.fits',
                                                                      save_results=settings['save_ff'])
        '''
            
        #else:
        # flatfield step
        result = calwebb_spec2.flat_field_step.FlatFieldStep.call(result, 
                                                                  output_dir=self.s2_red_dir,
                                                                  save_results=settings['save_ff'])
        self.s2_status['FF'] = True
        
        # source type step
        result = calwebb_spec2.srctype_step.SourceTypeStep.call(result,
                                                                output_dir=self.s2_red_dir,
                                                                save_results=settings['save_st'])
        self.s2_status['ST'] = True
        
        
# function to flag spatial outliers in the flat reference file, not used at the moment
def flag_outliers(image, ws=16, nsig=5):

    # Local median
    local_median = median_filter(image, ws)

    # Absolute deviation from local median
    deviation = np.abs(image - local_median)

    # Local MAD
    local_mad = median_filter(deviation, ws)

    # Robust standard deviation
    sigma = 1.4826 * local_mad

    # Avoid division by zero
    sigma[sigma == 0] = np.nan

    # Outlier score
    score = deviation / sigma

    return score > nsig

