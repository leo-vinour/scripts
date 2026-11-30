# -*- coding: utf-8 -*-
"""
Created on Mon Nov 26 14:03:25 2018

@author: stage-legos
"""

import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/model_analysis/')

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pds
from stats_functions import remove_nan_samples,make_classif
import os
import netCDF4 as nc4
import matplotlib.pyplot as plt
from data_plot_lib import make_cmap
import itertools as its
from extract_statistical_dataset import extract_statistical_dataset
from data_process_lib import generate_output_file_netcdf
cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise','turquoise','paleturquoise','lightcyan',
                    'azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

"""
This is the main script for statistical processing of model image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data

"""

processing_name = 'simus_moving_nest'
file_list_model = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/params_WRF_concat.nc'
outpath = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'+processing_name+'/'
path_save_figs = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/'
if not os.path.isdir(path_save_figs):
    os.system('mkdir -p '+path_save_figs)

data,exclude_IDs,radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,windmaxs_distrib,rmw_distrib,yslps_1,avg_eye_wind\
 = extract_statistical_dataset(file_list_model,path_out_proc,type_data='WRF',fct_smp=6)

deal_outl = 1

lats_eye = np.array(data.VAR_VALUE[data.VAR_NAME == 'LAT'].tolist())
        

#%% Classification of SAR images with respect to int_shp value (i.e. asymetry) %%#
# Goal : try several classifiers and several groups of variables in order to determine the
# optimal classifier and the optimal group of variables in relation with the asymetry
varlist_0 = ['INT_RATE_D3H','INT_RATE_D1H','INT_RATE_D3H','INT_RATE_D6H','INT_RATE_D12H']

for k in range(0,len(varlist_0)):
    var_0 = varlist_0[k]
    path_save_figs_ir = path_save_figs + var_0 + '/'

    if not os.path.isdir(path_save_figs_ir):
        os.system('mkdir -p '+path_save_figs_ir)

    if k>=1:
        var_labels = [[var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM']]

        inds_vars_classifiers = [np.array([np.arange(1,len(var_labels[0]))]),
                                 np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4)))]
        suffix = ['vortex_params','random_combinations_5vars_shp','random_combinations_5vars_rmw','random_combinations_5vars_mw','random_combinations_5vars_yslp']

    else:
        var_labels = [[var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_EXP_SHP_MID','VAR_EXP_MW_MID','VAR_EXP_SHP_LOW',
                       'VAR_EXP_SHP_HIGH','VAR_EXP_MW_LOW','VAR_EXP_MW_HIGH','SHP_TRANSFER','MW_TRANSFER']]
        suffix = ['vortex_params','temporal_params']

    
    out_files = [[','.join([var_labels[i][ii[iii]] for iii in range(0,len(ii))]) for ii in inds_vars_classifiers[i]] for i in range(0,len(var_labels))]
    
    group_names = [[','.join([var_labels[i][ii[iii]] for iii in range(0,len(ii))]) for ii in inds_vars_classifiers[i]] for i in range(0,len(var_labels))]
    
    threshold_maturity = [0.]
#%%
    classif = True
    if classif :
        
        total_scores = []
        total_avg_classif_score = []
        total_avg_scores = []
        max_scores = []
        max_scores_comb_names = []
        average_scores_allcombs = []
        
        for j in range(0,len(suffix)):#0,len(suffix)):
            print j
            deal_outl=1
            
            lims_tot = []
            
            acc_score_lda_preLDA = []
            acc_score_lda_postLDA = []
            qrt1_score_lda_preLDA = []
            qrt1_score_lda_postLDA = []
            qrt2_score_lda_preLDA = []
            qrt2_score_lda_postLDA = []
            
            acc_score_qda_preLDA = []
            acc_score_qda_postLDA = []
            qrt1_score_qda_preLDA = []
            qrt1_score_qda_postLDA = []
            qrt2_score_qda_preLDA = []
            qrt2_score_qda_postLDA = []
            
            len_dataset = []
            
            for jj in range(0,len(threshold_maturity)):
                
                for rnd in range(0,1):
                    print(str(rnd+1)+'/'+str(1))
        
                    varlabs = np.copy(var_labels[j]).tolist()
                    t_mat = threshold_maturity[jj]
                    IDs_not_mature = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<t_mat)[0]
                    IDs_not_mature_max = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<np.max(threshold_maturity))[0]
        
                    ###      images à enlever     ###
        
                    inds_del = IDs_not_mature
                    inds_del_max = IDs_not_mature_max
                    inds_del_2 = np.random.randint(0,len(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist()),len(inds_del_max)-len(inds_del))
        
                    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in varlabs]
                    varlist[-1] = np.random.random(size=len(varlist[0]))
                    nan_ind,varlist = remove_nan_samples(varlist)
                    
                    imgIDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[nan_ind==0]
        
                    ###      images à enlever     ###
                    varlist = np.array(varlist)
                    if deal_outl == 1:
                        varlist = np.delete(varlist,inds_del,1)
                        imgIDs = np.delete(imgIDs,inds_del,0)
                    varlist = np.delete(varlist,inds_del_2,1)
                    imgIDs = np.delete(imgIDs,inds_del_2,0)
                #
                #    if deal_outl == 1:
                #        varlist = np.delete(varlist,exclude_IDs,1)
                #        imgIDs = np.delete(imgIDs,exclude_IDs,0)
                    var_labels_plots = [data.VAR_LONG_NAME[data.VAR_NAME == i].tolist() for i in varlabs]
                    var_labels_plots[-1] = ['Random']
                    var_labels_plots = [i[0] for i in var_labels_plots]
                    ' inds_vars_classif : numbers of variables to be classed '
        
                    #inds_vars_classif = [0,0,0,0,0,0]
        
                    ' inds_vars_delete : for each variable, variables to be ignored for classification '
        
                    inds_vars_classif = np.zeros(len(inds_vars_classifiers[j])).astype(int)
                    len_dataset.append(len(varlist[0]))
                    class_up=5.
                    
                    bs = False
        
                    if (rnd == 0) & (jj == 0):
                        acc_score,lims,test_len,class_len = make_classif(varlist,varlabs,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers[j],
                                         deal_outl=False,classif_groups='amplitude',class_type='nb_samples',model_names=['Linear','Gaussian'],
                                         cmap_classes='coolwarm',rmv_center_classes=True,file_out=out_files[j],n_classes=3,
                                         fracs=[0.,0.33,0.66,1.],class_up=class_up,bootstrap=bs,n_bootstraps=2,dim_reduc=None,nb_comp_pca=0,
                                         make_plots=True)
                    else:
                        acc_score,lims,test_len,class_len = make_classif(varlist,varlabs,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers[j],
                                         deal_outl=False,classif_groups='amplitude',class_type='nb_samples',model_names=['Linear','Gaussian'],
                                         cmap_classes='coolwarm',rmv_center_classes=True,file_out=out_files[j],n_classes=3,
                                         fracs=[0.,0.33,0.66,1.],class_up=class_up,bootstrap=bs,n_bootstraps=2,dim_reduc=None,nb_comp_pca=0,
                                         make_plots=False)
                    
                    
                    #print('test_length = '+str(test_len)+'; class length = '+str(class_len))
                    lims_tot.append(lims)
                    
                    if rnd==0:
                        model_names = [acc_score[0][0][i] for i in range(0,len(acc_score[0][0]))]
                        acc_score_avg = np.array([np.transpose(np.array([np.array(i)[1] for i in np.array(acc_score)]),(1,0))],dtype=float)
                    else:
                        acc_score_i = np.array([np.transpose(np.array([np.array(i)[1] for i in np.array(acc_score)]),(1,0))],dtype=float)
                        acc_score_avg = np.concatenate((acc_score_avg,acc_score_i),axis=0)
                
                if bs == False:
        
                    acc_score_total = np.mean(acc_score_avg,axis=0)
                    qrt1_score_total = np.quantile(acc_score_avg,0.25,axis=0)
                    qrt2_score_total = np.quantile(acc_score_avg,0.75,axis=0)
                    
                else:

                    acc_score_total = np.mean(acc_score_avg,axis=0)
                    qrt1_score_total = np.quantile(acc_score_avg,0.25,axis=0)
                    qrt2_score_total = np.quantile(acc_score_avg,0.75,axis=0)

            lims = [' - '.join(['%.3f' %(kk[1][1]),'%.3f' %(kk[0][0])]) for kk in lims_tot]
        
            mean_score_vars_allmodels = []
            varnames  = varlabs[1::]
            var_groups = [ii.split(',') for ii in group_names[j]]
            for m in range(0,len(model_names)):
                mean_acc_score_vars = []
                for varname in varnames : 
                    mean_acc_score_vars.append(np.mean(acc_score_total[m,np.where(np.array([varname in group for group in var_groups]))[0]]))
                mean_score_vars_allmodels.append(mean_acc_score_vars)
                fig, ax = plt.subplots()
                ax.bar(varnames,mean_acc_score_vars,width=0.5)
                plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
                         rotation_mode="anchor")
                ax.set_title("Average classification score, "+model_names[m])
                plt.ylim((np.min(mean_acc_score_vars)-0.05,np.max(mean_acc_score_vars)+0.05))
                fig.tight_layout()
                plt.savefig(path_save_figs_ir+'average_score_all_variables_model_'+suffix[j]+'_'+str(m)+'.png')
                plt.close(fig)
        
                score_matrix = np.tile(np.arange(1,len(varlabs)),(len(varlabs)-1,1))*0.
                name_matrix = np.array(np.tile(np.arange(1,len(varlabs)),(len(varlabs)-1,1))*0.,dtype='str')
                for i in range(0,len(acc_score_total[m])):
                    score_matrix[(inds_vars_classifiers[j][i]-1)[0],(inds_vars_classifiers[j][i]-1)[1]] = acc_score_total[m,i]
                    name_matrix[(inds_vars_classifiers[j][i]-1)[0],(inds_vars_classifiers[j][i]-1)[1]] = '\n'.join(var_groups[i])
                score_matrix = np.ma.array(np.transpose(score_matrix))
                score_matrix.mask = score_matrix*0
                score_matrix.mask[np.triu_indices_from(score_matrix.mask)] = True
                name_matrix = np.ma.array(np.transpose(name_matrix))
                name_matrix.mask = score_matrix*0
                name_matrix.mask[np.triu_indices_from(name_matrix.mask)] = True

            best_combs = np.sort(acc_score_total.mean(axis=0))[::-1]
            max_scores.append(best_combs[0:10]) 
            max_scores_comb_names.append([group_names[j][np.where(acc_score_total.mean(axis=0)==ii)[0][0]] for ii in best_combs[0:10]])
            mean_score_vars_allmodels = np.array(mean_score_vars_allmodels)
            mean_score_by_var = np.mean(mean_score_vars_allmodels,axis=0)
            total_score_by_var = np.mean([[np.where(mean_score_vars_allmodels[m,i]==np.sort(mean_score_vars_allmodels,axis=1)[m])[0].min() for i in range(0,len(mean_score_vars_allmodels[m]))] for m in range(0,len(mean_score_vars_allmodels))],axis=0)/len(varnames)

            total_avg_classif_score.append(np.mean(acc_score_total))
            total_scores.append(total_score_by_var)
            total_avg_scores.append(mean_score_by_var)
            average_scores_allcombs.append(acc_score_total.mean(axis=0))
        
        classif_vars = [max_scores,max_scores_comb_names,mean_score_vars_allmodels,total_avg_classif_score,total_scores,total_avg_scores,average_scores_allcombs]
        for v in range(0,len(classif_vars)) :
            array = classif_vars[v]
            if type(array[0]) != np.float64:
                len_max = np.max(np.array([len(ii) for ii in array]))
                if not 'string' in str(type(array[0][0])):
                    for r in range(0,len(array)) :
                        row = array[r]
                        while len(row)<len_max:
                            row = np.concatenate((row,[np.nan]))
                        array[r] = row
                    array = np.ma.array(array)
                    array.mask = array*0
                    array.mask[np.ma.where(np.isnan(array))[0]] = True
                else:
                    for r in range(0,len(array)) :
                        row = array[r]
                        while len(row)<len_max:
                            row = np.concatenate((row,['']))
                        array[r] = row
                    array = np.ma.array(array,mask=np.zeros(np.array(array).shape))
                    array.mask[np.where(array=='')[0]] = True
            classif_vars[v] = array
        [max_scores,max_scores_comb_names,mean_score_vars_allmodels,total_avg_classif_score,total_scores,total_avg_scores,average_scores_allcombs] = classif_vars
        
        dict_classif = {'max_scores':max_scores,'max_scores_comb_names':max_scores_comb_names,'mean_score_vars_allmodels':mean_score_vars_allmodels,\
                        'total_avg_classif_score':total_avg_classif_score,'total_scores':total_scores,\
                        'total_avg_scores':total_avg_scores,'average_scores_allcombs':average_scores_allcombs}
        pd_dict_classif = pds.DataFrame(data=[dict_classif])
        generate_output_file_netcdf(pd_dict_classif,outpath,var_0,'classif_scores')
    else:
        
        nc = nc4.Dataset(outpath+var_0+'/'+'classif_scores'+'_'+var_0+'.nc','r')
        max_scores = nc.variables['max_scores'][:]
        max_scores_comb_names = nc.variables['max_scores_comb_names'][:]
        mean_score_vars_allmodels = nc.variables['mean_score_vars_allmodels'][:]
        total_avg_classif_score = nc.variables['total_avg_classif_score'][:]
        total_scores = nc.variables['total_scores'][:]
        total_avg_scores = nc.variables['total_avg_scores'][:]
        average_scores_allcombs = nc.variables['average_scores_allcombs'][:]

    total_labels = np.array([np.array(ii[1::]) for ii in var_labels])
    
    
    for ii in range(0,len(total_scores)):
        if len(total_scores[ii])<np.max([len(k) for k in total_scores]):
            total_scores[ii] = np.concatenate((total_scores[ii],np.zeros(np.max([len(k) for k in total_scores])-len(total_scores[ii]))))
            total_avg_scores[ii] = np.concatenate((total_avg_scores[ii],np.zeros(np.max([len(k) for k in total_avg_scores])-len(total_avg_scores[ii]))))
            total_labels[ii] = np.concatenate((total_labels[ii],np.repeat('NOVAR',np.max([len(k) for k in total_labels])-len(total_labels[ii]))))
    total_avg_scores = np.array([list(ii) for ii in total_avg_scores])
    total_scores = np.array([list(ii) for ii in total_scores])
    total_labels = np.array([list(ii) for ii in total_labels])
    
    score_vortex_only = max_scores[0]
    name_vortex_only = max_scores_comb_names[0]
    max_scores_proc = max_scores[1::]
    max_scores_comb_names_proc = max_scores_comb_names[1::]
    
    for ii in range(1,len(max_scores_proc)):
        if len(max_scores_proc[ii])<np.max([len(k) for k in max_scores_proc]):
            max_scores_proc[ii] = np.concatenate((max_scores_proc[ii],np.zeros(np.max([len(k) for k in max_scores_proc])-len(max_scores_proc[ii]))))
            max_scores_comb_names_proc[ii] = np.concatenate((max_scores_comb_names_proc[ii],\
                                      np.repeat('NONE',np.max([len(k) for k in max_scores_comb_names_proc])\
                                                -len(max_scores_comb_names_proc[ii]))))
    
    max_scores_proc = np.array([list(ii) for ii in max_scores_proc])
    max_scores_comb_names_proc = np.array([list(ii) for ii in max_scores_comb_names_proc])
    
#    xlabels = ['all combinations']
#    vars_total = ['MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','SHP','RMW','YSLP','MW','RANDOM']
#    var_names_total = []
#    fig,ax = plt.subplots(figsize=(8,4))
#    mean_scores_allcombs = []
#    max_scores_allcombs = []
#    min_scores_allcombs = []
#    for var_tot in vars_total:
#        if var_tot in total_labels:
#            var_names_total.append(var_tot)
#            mean_scores_allcombs.append(np.mean(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
#            max_scores_allcombs.append(np.max(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
#            min_scores_allcombs.append(np.min(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
#        else:
#            suf = ['WN1','WN2','WN3','WN4','WN5']
#            vars_azim = np.concatenate((['VAR_'+var_tot],[var_tot+'_'+ii for ii in suf]))
#            for var_azim in vars_azim:
#                print var_azim
#                var_names_total.append(var_azim)
#                mean_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
#                max_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
#                min_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
#    mean_scores_allcombs = np.array(mean_scores_allcombs)
#    max_scores_allcombs = np.array(max_scores_allcombs)
#    min_scores_allcombs = np.array(min_scores_allcombs)
#    ax.bar(np.arange(0,len(var_names_total))-0.15,mean_scores_allcombs,
#           yerr=[mean_scores_allcombs-min_scores_allcombs,max_scores_allcombs-mean_scores_allcombs],
#           width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5)
#    ax.set_ylim((np.min(total_avg_scores[total_avg_scores>0.]),np.max(total_avg_scores)+0.01))
#    ax.set_xticks(np.arange(0,len(var_names_total)))
#    ax.set_ylabel('Average prediction score')
#    xticklabels = [data.VAR_LONG_NAME[data.VAR_NAME==ii].values[0] for ii in var_names_total[0:-1]]
#    xticklabels.append('Random')
#    xlims = [ax.get_xlim()[0],ax.get_xlim()[1]]
#    ax.hlines(y=np.mean(mean_scores_allcombs),xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
#    hline_all = ax.hlines(y=np.mean(mean_scores_allcombs),xmin=xlims[0],xmax=xlims[1],color='lightgrey',lw=2,label=xlabels[0])
#    ax.set_xlim(xlims)
#    ax.set_xticklabels(xticklabels)
#    plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
#             rotation_mode="anchor")
#    plt.tight_layout()
#    plt.grid(True,axis='y')
#    plt.savefig(path_save_figs_ir+'comp_all_main_vars_total_scores.png',dpi=200)
#    
#    vars_total = ['MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','SHP','RMW_AZIM_AVG','YSLP','MW','RANDOM']
#    var_names_total = []
#    fig,ax = plt.subplots(figsize=(8,4))
#    mean_scores_allcombs = []
#    max_scores_allcombs = []
#    min_scores_allcombs = []
#    for var_tot in vars_total:
#        if var_tot in total_labels:
#            var_names_total.append(var_tot)
#            mean_scores_allcombs.append(np.mean(total_scores[np.where(total_labels==var_tot)][0:4]))
#            max_scores_allcombs.append(np.max(total_scores[np.where(total_labels==var_tot)][0:4]))
#            min_scores_allcombs.append(np.min(total_scores[np.where(total_labels==var_tot)][0:4]))
#        else:
#            suf = ['WN1','WN2','WN3','WN4','WN5']
#            vars_azim = np.concatenate((['VAR_'+var_tot],[var_tot+'_'+ii for ii in suf]))
#            for var_azim in vars_azim:
#                var_names_total.append(var_azim)
#                mean_scores_allcombs.append(total_scores[np.where(total_labels==var_azim)][0:1])
#                max_scores_allcombs.append(total_scores[np.where(total_labels==var_azim)][0:1])
#                min_scores_allcombs.append(total_scores[np.where(total_labels==var_azim)][0:1])
#    mean_scores_allcombs = np.array(mean_scores_allcombs)
#    max_scores_allcombs = np.array(max_scores_allcombs)
#    min_scores_allcombs = np.array(min_scores_allcombs)
#    ax.bar(np.arange(0,len(var_names_total))-0.15,mean_scores_allcombs,
#           yerr=[mean_scores_allcombs-min_scores_allcombs,max_scores_allcombs-mean_scores_allcombs],
#           width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5,label=xlabels[0])
#    ax.set_ylim((np.min(total_scores)-0.05,np.max(total_scores)))
#    ax.set_xticks(np.arange(0,len(var_names_total)))
#    ax.set_ylabel('Average contribution')
#    xticklabels = [data.VAR_LONG_NAME[data.VAR_NAME==ii].values[0] for ii in var_names_total[0:-1]]
#    xticklabels.append('Random')
#    xlims = [ax.get_xlim()[0],ax.get_xlim()[1]]
#    ax.set_xlim(xlims)
#    ax.set_xticklabels(xticklabels)
#    plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
#             rotation_mode="anchor")
#    plt.tight_layout()
#    plt.legend(loc='lower left',ncol=2)
#    plt.grid(True,axis='y')
#    plt.savefig(path_save_figs_ir+'comp_all_main_vars_total_sum_ranks.png',dpi=200)
#    
    
#    vars_total = ['MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','SHP','RMW_AZIM_AVG','YSLP','MW','RANDOM']
#    var_names_total = []
#    fig,ax = plt.subplots(figsize=(8,4))
#    mean_scores_allcombs = []
#    max_scores_allcombs = []
#    min_scores_allcombs = []
#    mean_scores_3wns = []
#    max_scores_3wns = []
#    min_scores_3wns = []
#    for var_tot in vars_total:
#        if var_tot in total_labels:
#            var_names_total.append(var_tot)
#            mean_scores_allcombs.append(np.mean(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
#            max_scores_allcombs.append(np.max(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
#            min_scores_allcombs.append(np.min(total_avg_scores[np.where(total_labels==var_tot)][0:4]))
#        else:
#            suf = ['WN1','WN2','WN3','WN4','WN5']
#            vars_azim = np.concatenate((['VAR_'+var_tot],[var_tot+'_'+ii for ii in suf]))
#            for var_azim in vars_azim:
#                var_names_total.append(var_azim)
#                mean_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
#                max_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
#                min_scores_allcombs.append(total_avg_scores[np.where(total_labels==var_azim)][0:1])
#    mean_scores_allcombs = np.array(mean_scores_allcombs)
#    max_scores_allcombs = np.array(max_scores_allcombs)
#    min_scores_allcombs = np.array(min_scores_allcombs)
#    ax.bar(np.arange(0,len(var_names_total))-0.15,mean_scores_allcombs,
#           yerr=[mean_scores_allcombs-min_scores_allcombs,max_scores_allcombs-mean_scores_allcombs],
#           width=0.25,color='lightgrey',edgecolor='k',linewidth=0.5,label=xlabels[0])
#    ax.set_ylim((np.min(total_avg_scores[total_avg_scores>0.])-0.05,np.max(total_avg_scores)))
#    ax.set_xticks(np.arange(0,len(var_names_total)))
#    ax.set_ylabel('Average prediction score')
#    xticklabels = [data.VAR_LONG_NAME[data.VAR_NAME==ii].values[0] for ii in var_names_total[0:-1]]
#    xticklabels.append('Random')
#    xlims = [ax.get_xlim()[0],ax.get_xlim()[1]]
#    ax.set_xlim(xlims)
#    ax.set_xticklabels(xticklabels)
#    plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
#             rotation_mode="anchor")
#    plt.tight_layout()
#    plt.legend(loc='lower left',ncol=2)
#    plt.grid(True,axis='y')
#    plt.savefig(path_save_figs_ir+'comp_all_main_vars_total_sum_scores.png',dpi=200)
##        
#        fig,ax = plt.subplots()
#        ax.bar(suffix,total_avg_classif_score)
#        
#        inds_data = np.where(max_scores_comb_names_proc!='NONE')
#        group_names = ['vortex_only','eye_shape','RMW_AZIM_AVG','mw','yslp']
#        for j in range(0,len(max_scores_proc[1:5])):
#            ax.bar(max_scores_comb_names_proc[j][::-1],max_scores_proc[j][::-1])
#        ax.set_ylim(np.min(max_scores_proc[inds_data])-0.01,np.max(max_scores_proc[inds_data])+0.01)
#        plt.setp(ax.get_xticklabels(), rotation=60, ha="right",
#                 rotation_mode="anchor")
#        plt.savefig(path_save_figs_ir+'best_combinations_separate_signals_'+group_names[j]+'.png',dpi=200)
#        
    def get_long_label(var_short_name,data):
        if var_short_name=='NONE':
            return 'None'
        if var_short_name=='RANDOM':
            return 'Random'
        else:
            return data.VAR_LONG_NAME[data.VAR_NAME==var_short_name].values[0]
    
    scores_allcombs,names_allcombs = np.array(average_scores_allcombs[1::]).ravel(),np.array(out_files[1::]).ravel()
    scores = np.array([(scores_allcombs[ii],names_allcombs[ii]) for ii in range(0,len(scores_allcombs))],dtype=[('comb_score', float), ('comb_name', 'S50')])
    sorted_scores = np.sort(scores,order='comb_score')
    
    max_scores_comb_long_names = np.array(np.copy(max_scores_comb_names_proc),dtype='|S100')
    for i in range(0,len(max_scores_comb_names_proc)):
        for j in range(0,len(max_scores_comb_names_proc[0])):
            long_label = [get_long_label(ii,data) for ii in max_scores_comb_names_proc[i,j].split(',')]
            max_scores_comb_long_names[i,j] = ' + '.join(long_label[0:len(long_label)/2])+'\n+ '+' + '.join(long_label[len(long_label)/2::])
    fig,ax = plt.subplots(figsize=(10,5))
    ax.bar([max_scores_comb_names_proc[np.where(max_scores_proc==jj)][0] for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]],
                                  np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]*100.,width=0.3,color='lightgrey',edgecolor='k',linewidth=0.5)
    xlims = ax.get_xlim()
    ax.hlines(y=score_vortex_only*100.,xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
#        ax.annotate(s='score with only vortex parameters',xy=(1.5,score_vortex_only[0]*100),xytext=(1.5,score_vortex_only[0]*100+4.5),ha='center',va='center',\
#                         arrowprops=dict(arrowstyle="-",alpha=0.2),bbox=dict(fc='white',alpha=0.8))
    ax.set_ylim((min((np.min(np.sort(max_scores_proc.flatten())[::-1][0:10])-0.005)*100.,(score_vortex_only[0]-0.002)*100.),\
                 (np.max(np.sort(max_scores_proc.flatten())[::-1][0:10])+0.005)*100.))
    ax.set_xlim(xlims)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right",
         rotation_mode="anchor")
    plt.grid(True,axis='y')
    plt.ylabel('Average prediction score on 10 models (%)')
    plt.tight_layout()
    plt.savefig(path_save_figs_ir+'best_combinations_separate_signals_10best.png',dpi=200)
    
#%%


print('plots generated, stats OK !')

