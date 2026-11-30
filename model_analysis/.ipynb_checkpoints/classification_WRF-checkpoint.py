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
import matplotlib as mpl
from data_plot_lib import make_cmap
import itertools as its
from extract_statistical_dataset import extract_statistical_dataset, get_long_label
from data_process_lib import generate_output_file_netcdf
cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise','turquoise','paleturquoise','lightcyan',
                    'azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])

"""
This is the main script for statistical processing of model image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data

"""

processing_name = 'simus_moving_nest'
run_name = 'cmp_dt_int_allsmp'
file_list_model = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+processing_name+'/params_WRF_concat.nc'
outpath = '/home/datawork-cersat-public/project/shoc/model_stat_analysis/'+run_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/model_processing_leo/'+processing_name+'/'
path_save_figs = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/wrf_data/'+run_name+'/'
if not os.path.isdir(path_save_figs):
    os.system('mkdir -p '+path_save_figs)
if not os.path.isdir(outpath):
    os.system('mkdir -p '+outpath)
    

data,exclude_IDs,[radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,windmaxs_distrib,\
windmaxs_distrib_smth,rmw_distrib,yslps_1,avg_eye_wind,time_vects,int_vects] = extract_statistical_dataset(file_list_model,path_out_proc,type_data='WRF',fct_smp=1)

lats_eye = np.array(data.VAR_VALUE[data.VAR_NAME == 'LAT'].tolist())

""" Params Classif """
n_bs=4 #number of bootstraps
bs_bool=1 #do bootstrap
n_rnd=5 #number of random iterations
classif = False

#%% Classification of SAR images with respect to int_shp value (i.e. asymetry) %%#
# Goal : try several classifiers and several groups of variables in order to determine the
# optimal classifier and the optimal group of variables in relation with the asymetry

varlist_0 = ['INT_RATE_D12H','INT_RATE_D18H','INT_RATE_D24H','INT_RATE_D36H','INT_RATE_D48H']
proc_names = ['TEMP_D12H_CMPDT','TEMP_D18H_CMPDT','TEMP_D24H_CMPDT','TEMP_D36H_CMPDT','TEMP_D48H_CMPDT']

grps_plot_fig = [np.arange(0,5)]
grps_names = ['dt_vmax']
grps_names_long = ['$\partial_{t}(V_{MAX})$']
figs_bs=[]
axs_bs = []
for fg in range(0,len(grps_plot_fig)):
    fig,ax = plt.subplots(figsize=(5,2.))
    figs_bs.append(fig)
    axs_bs.append(ax)

figs_bv=[]
axs_bv = []
for fg in range(0,len(grps_plot_fig)):
    fig,ax = plt.subplots(figsize=(5,3.))
    figs_bv.append(fig)
    axs_bv.append(ax)

figs_ms=[]
axs_ms = []
for fg in range(0,len(grps_plot_fig)):
    fig,ax = plt.subplots(figsize=(5,3.5))
    figs_ms.append(fig)
    axs_ms.append(ax)

for k in range(0,len(varlist_0)):

    var_0 = varlist_0[k]
    
    print('\n'+proc_names[k]+'\n')
    
    path_save_figs_ir = path_save_figs + proc_names[k] + '/'

    if not os.path.isdir(path_save_figs_ir):
        os.system('mkdir -p '+path_save_figs_ir)

    if k>=10:
        var_labels = [[var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_DVDR','DVDR_WN1','DVDR_WN2','DVDR_WN3','DVDR_WN4','DVDR_WN5','RANDOM']]

        suffix = ['vortex_params','random_combinations_5vars_shp','random_combinations_5vars_rmw','random_combinations_5vars_mw','random_combinations_5vars_yslp']

        inds_vars_classifiers = [np.array([np.arange(1,len(var_labels[0]))]),
                                 np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4))),
                                 np.array(list(its.combinations(np.arange(1,len(var_labels[2])),4))),
                                 np.array(list(its.combinations(np.arange(1,len(var_labels[3])),4))),
                                 np.array(list(its.combinations(np.arange(1,len(var_labels[4])),4)))]

    else:
        var_labels = [[var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','RANDOM'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','DT_NC_GRAD','DT_EYEWALL_GRAD_v_RK','NC_GRAD','EYEWALL_GRAD_v_RK','SHP_TRANSFER_CNT','MW_TRANSFER_CNT','VAR_EXP_SHP_HIGH','VAR_EXP_MW_HIGH','RANDOM'],
                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','DT_NC_GRAD','DT_EYEWALL_GRAD_v_RK','NC_GRAD','EYEWALL_GRAD_v_RK','SHP_TRANSFER_CNT','MW_TRANSFER_CNT','VAR_EXP_SHP_HIGH','VAR_EXP_MW_HIGH','RANDOM']]
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','NC_GRAD','VAR_EXP_SHP_LOW','VAR_EXP_MW_LOW','VAR_EXP_RMW_LOW','VAR_EXP_DVDR_LOW','RANDOM'],
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','NC_GRAD','VAR_EXP_SHP_MID','VAR_EXP_MW_MID','VAR_EXP_RMW_MID','VAR_EXP_DVDR_MID','RANDOM'],
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','NC_GRAD','VAR_EXP_SHP_HIGH','VAR_EXP_MW_HIGH','VAR_EXP_RMW_HIGH','VAR_EXP_DVDR_HIGH','RANDOM']]
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','DT_NC_GRAD','SHP_TRANSFER_CNT','MW_TRANSFER_CNT','DVDR_TRANSFER_CNT','RMW_TRANSFER_CNT','RANDOM'],
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','DT_NC_GRAD','VAR_EXP_MW_HIGH','DT_VAR_EXP_MW_HIGH','VAR_EXP_DVDR_HIGH','DT_VAR_EXP_DVDR_HIGH','RANDOM'],
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','NC_GRAD','SHP_TRANSFER_CNT','MW_TRANSFER_CNT','DVDR_TRANSFER_CNT','RMW_TRANSFER_CNT','RANDOM'],
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','NC_GRAD','VAR_EXP_SHP_LOW','VAR_EXP_MW_LOW','VAR_EXP_RMW_LOW','VAR_EXP_DVDR_LOW','RANDOM'],
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','NC_GRAD','VAR_EXP_SHP_MID','VAR_EXP_MW_MID','VAR_EXP_RMW_MID','VAR_EXP_DVDR_MID','RANDOM'],
#                      [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','NC_GRAD','VAR_EXP_SHP_HIGH','VAR_EXP_MW_HIGH','VAR_EXP_RMW_HIGH','VAR_EXP_DVDR_HIGH','RANDOM']]

        suffix = ['control','temporal_grad_wnt','all_vars']#,'temporal_params_low_wns','temporal_params_mid','temporal_params_high']

        inds_vars_classifiers = [np.array([np.arange(1,len(var_labels[0]))]),
                                 np.array([np.arange(1,len(var_labels[1]))]),
                                 np.array(list(its.combinations(np.arange(1,len(var_labels[2])),4)))]
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[2])),4))),
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[3])),4))),
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[4])),4)))]
#        inds_vars_classifiers = [np.array([np.arange(1,len(var_labels[0]))]),
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4))),
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[2])),4))),
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[3])),4))),
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[4])),4))),
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[5])),4))),
#                                 np.array(list(its.combinations(np.arange(1,len(var_labels[6])),4)))]

    out_files = [[','.join([var_labels[i][ii[iii]] for iii in range(0,len(ii))]) for ii in inds_vars_classifiers[i]] for i in range(0,len(var_labels))]
    out_files[1]='all_vars'

    group_names = [[','.join([var_labels[i][ii[iii]] for iii in range(0,len(ii))]) for ii in inds_vars_classifiers[i]] for i in range(0,len(var_labels))]
    #group_names.append(['all_vars'])
    threshold_maturity = [0.]

    if classif :

        total_scores = []
        total_avg_classif_score = []
        total_avg_scores = []
        max_scores = []
        max_scores_comb_names = []
        average_scores_allcombs = []
        stds_scores_allcombs = []

        for j in range(0,len(suffix)):#0,len(suffix)):
            print suffix[j]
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

                rnds = n_rnd
                print('starting random iterations :\n')
                for rnd in range(0,rnds):

                    print(str(rnd+1)+'/'+str(rnds))

                    varlabs = np.copy(var_labels[j]).tolist()
                    t_mat = threshold_maturity[jj]
                    IDs_not_mature = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<t_mat)[0]
                    IDs_not_mature_max = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<np.max(threshold_maturity))[0]

                    ###      images à enlever     ###

#                    inds_random = np.random.choice(len(var),len(var)/fct_smp)
#                    var = var[inds_random]

                    inds_del = IDs_not_mature
                    inds_del_max = IDs_not_mature_max
                    inds_del_2 = np.random.randint(0,len(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist()),len(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())/10)


                    varlist = [data.VAR_VALUE[data.VAR_NAME == i].tolist() for i in varlabs]
                    var_labels_plots = [data.VAR_LONG_NAME[data.VAR_NAME == i].tolist() for i in varlabs]
                    if 'RANDOM' in varlabs:
                        varlist[np.where(np.array(varlabs)=='RANDOM')[0][0]] = np.random.random(size=len(varlist[0]))
                        var_labels_plots[np.where(np.array(varlabs)=='RANDOM')[0][0]] = ['Random']

                    var_labels_plots = [i[0] for i in var_labels_plots]

                    nan_ind,varlist = remove_nan_samples(varlist)
                  
                    imgIDs = np.array(data.VAR_VALUE[data.VAR_NAME=='ID'].tolist())[nan_ind==0]

                    ###      images à enlever     ###
                    varlist = np.array(varlist)
                    if deal_outl == 1:
                        varlist = np.delete(varlist,inds_del,1)
                        imgIDs = np.delete(imgIDs,inds_del,0)
                    varlist = np.delete(varlist,inds_del_2,1)
                    imgIDs = np.delete(imgIDs,inds_del_2,0)
                    
                    inds_random = np.random.choice(len(varlist[0]),len(varlist[0])/4)
                    varlist = varlist[:,inds_random]
                    imgIDs = imgIDs[inds_random]

                #
                #    if deal_outl == 1:
                #        varlist = np.delete(varlist,exclude_IDs,1)
                #        imgIDs = np.delete(imgIDs,exclude_IDs,0)
                    ' inds_vars_classif : numbers of variables to be classed '

                    #inds_vars_classif = [0,0,0,0,0,0]

                    ' inds_vars_delete : for each variable, variables to be ignored for classification '

                    inds_vars_classif = np.zeros(len(inds_vars_classifiers[j])).astype(int)
                    len_dataset.append(len(varlist[0]))
                    class_up=5.

                    bs = bs_bool

                    if (rnd == 0) & (jj == 0):
                        acc_score,lims,test_len,class_len = make_classif(varlist,varlabs,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers[j],
                                         file_out=out_files[j],deal_outl=False,classif_groups='amplitude',class_type='fraction',model_names=['Linear','Gaussian'],
                                         cmap_classes='coolwarm',rmv_center_classes=True,n_classes=3,
                                         fracs=[0.,0.33,0.66,1.],class_up=class_up,bootstrap=bs,n_bootstraps=n_bs,dim_reduc=None,nb_comp_pca=0,
                                         make_plots=True)
                    else:
                        acc_score,lims,test_len,class_len = make_classif(varlist,varlabs,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers[j],
                                         deal_outl=False,classif_groups='amplitude',class_type='fraction',model_names=['Linear','Gaussian'],
                                         cmap_classes='coolwarm',rmv_center_classes=True,file_out=out_files[j],n_classes=3,
                                         fracs=[0.,0.33,0.66,1.],class_up=class_up,bootstrap=bs,n_bootstraps=n_bs,dim_reduc=None,nb_comp_pca=0,
                                         make_plots=False)

                    lims_tot.append(lims)

                    if rnd==0:
                        model_names = [acc_score[0][0][i] for i in range(0,len(acc_score[0][0]))]
                        acc_score_avg = np.array([np.transpose(np.array([np.array(i)[1] for i in np.array(acc_score)]),(1,0))],dtype=float)
                        if bs:
                            acc_score_std = np.array([np.transpose(np.array([np.array(i)[2] for i in np.array(acc_score)]),(1,0))],dtype=float)
                    else:
                        acc_score_i = np.array([np.transpose(np.array([np.array(i)[1] for i in np.array(acc_score)]),(1,0))],dtype=float)
                        acc_score_avg = np.concatenate((acc_score_avg,acc_score_i),axis=0)
                        if bs:
                            acc_score_std_i = np.array([np.transpose(np.array([np.array(i)[2] for i in np.array(acc_score)]),(1,0))],dtype=float)
                            acc_score_std = np.concatenate((acc_score_std,acc_score_std_i),axis=0)

                if bs == False:

                    acc_score_total = np.mean(acc_score_avg,axis=0)
                    std_score_total = np.std(acc_score_avg,axis=0)
                    #qrt1_score_total = np.quantile(acc_score_avg,0.25,axis=0)
                    #qrt2_score_total = np.quantile(acc_score_avg,0.75,axis=0)

                else:

                    acc_score_total = np.mean(acc_score_avg,axis=0)
                    std_score_total = np.mean(acc_score_std,axis=0)                    
                    #qrt1_score_total = np.quantile(acc_score_avg,0.25,axis=0)
                    #qrt2_score_total = np.quantile(acc_score_avg,0.75,axis=0)

            lims = [' - '.join(['%.3f' %(kk[1][1]),'%.3f' %(kk[0][0])]) for kk in lims_tot]

            mean_score_vars_allmodels = []
            varnames  = varlabs[1::]
            var_groups = [ii.split(',') for ii in group_names[j]]
            for m in range(0,len(model_names)):
                mean_acc_score_vars = []
                for varname in varnames : 
                    mean_acc_score_vars.append(np.mean(acc_score_total[m,np.where(np.array([varname in group for group in var_groups]))[0]]))
                mean_score_vars_allmodels.append(mean_acc_score_vars)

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
            max_scores.append(best_combs[0:20]) 
            max_scores_comb_names.append([group_names[j][np.where(acc_score_total.mean(axis=0)==ii)[0][0]] for ii in best_combs[0:20]])
            mean_score_vars_allmodels = np.array(mean_score_vars_allmodels)
            mean_score_by_var = np.mean(mean_score_vars_allmodels,axis=0)
            total_score_by_var = np.mean([[np.where(mean_score_vars_allmodels[m,i]==np.sort(mean_score_vars_allmodels,axis=1)[m])[0].min() for i in range(0,len(mean_score_vars_allmodels[m]))] for m in range(0,len(mean_score_vars_allmodels))],axis=0)/len(varnames)

            total_avg_classif_score.append(np.mean(acc_score_total))
            total_scores.append(total_score_by_var)
            total_avg_scores.append(mean_score_by_var)
            average_scores_allcombs.append(acc_score_total.mean(axis=0))
            stds_scores_allcombs.append(std_score_total.mean(axis=0))

        classif_vars = [np.copy(np.array(max_scores)),np.copy(np.array(max_scores_comb_names)),np.copy(np.array(mean_score_vars_allmodels)),\
                        np.copy(np.array(total_avg_classif_score)),np.copy(np.array(total_scores)),\
                        np.copy(np.array(total_avg_scores)),np.copy(np.array(average_scores_allcombs)),\
                        np.copy(np.array(stds_scores_allcombs))]
        for v in range(0,len(classif_vars)):
            array = classif_vars[v]
            if type(array[0]) != np.float64:
                len_max = np.max(np.array([len(ii) for ii in array]))
                if not 'str' in str(type(array[0][0])):
                    array_new = np.zeros((len(array),len_max))
                    for r in range(0,len(array)) :
                        row = np.array(array[r])
                        while len(row)<len_max:
                            row = np.concatenate((row,[np.nan]))
                        array_new[r] = row
                    array_new = np.ma.array(array_new,mask=np.zeros(np.array(array_new).shape))
                    array_new.mask[np.ma.where(np.isnan(array_new))] = True
                else:
                    array_new = np.array(np.zeros((len(array),len_max)),dtype='|S80')
                    for r in range(0,len(array)) :
                        row = array[r]
                        while len(row)<len_max:
                            row = np.concatenate((row,['']))
                        array_new[r] = row
                    array_new = np.ma.array(array_new,mask=np.zeros(np.array(array_new).shape))
                    array_new.mask[np.ma.where(array_new=='')[0]] = True
            classif_vars[v] = array_new

        [max_scores,max_scores_comb_names,mean_score_vars_allmodels,total_avg_classif_score,total_scores,\
         total_avg_scores,average_scores_allcombs,stds_scores_allcombs] = classif_vars

        dict_classif = {'max_scores':max_scores,'max_scores_comb_names':max_scores_comb_names,'mean_score_vars_allmodels':mean_score_vars_allmodels,\
                        'total_avg_classif_score':total_avg_classif_score,'total_scores':total_scores,\
                        'total_avg_scores':total_avg_scores,'average_scores_allcombs':average_scores_allcombs,\
                        'stds_scores_allcombs':stds_scores_allcombs}
        pd_dict_classif = pds.DataFrame(data=[dict_classif])
        generate_output_file_netcdf(pd_dict_classif,outpath,proc_names[k],'classif_scores')

    else:

        nc = nc4.Dataset(outpath+proc_names[k]+'/'+'classif_scores'+'_'+proc_names[k]+'.nc','r')
        average_scores_allcombs = nc.variables['average_scores_allcombs'][:].squeeze()
        nc.close()
    
    score_vortex_only = average_scores_allcombs[0][~average_scores_allcombs[0].mask]
    score_allvars = average_scores_allcombs[1][~average_scores_allcombs[1].mask]
    
    best_combs = np.sort(average_scores_allcombs)[2::,::-1]
    max_scores = best_combs[:,0:100]
    max_scores_comb_names = [[group_names[2::][kk][np.where(average_scores_allcombs[2::][kk]==ii)[0][0]] for ii in max_scores[kk]] for kk in range(0,len(max_scores))]

    max_scores_proc = max_scores
    max_scores_comb_names_proc = max_scores_comb_names

    for ii in range(0,len(max_scores_proc)):
        if len(max_scores_proc[ii])<np.max([len(kk) for kk in max_scores_proc]):
            max_scores_proc[ii] = np.concatenate((max_scores_proc[ii],np.zeros(np.max([len(kk) for kk in max_scores_proc])-len(max_scores_proc[ii]))))
            max_scores_comb_names_proc[ii] = np.concatenate((max_scores_comb_names_proc[ii],\
                                      np.repeat('NONE',np.max([len(kk) for kk in max_scores_comb_names_proc])\
                                                -len(max_scores_comb_names_proc[ii]))))

    max_scores_proc = np.array([list(ii) for ii in max_scores_proc])
    max_scores_comb_names_proc = np.array([list(ii) for ii in max_scores_comb_names_proc])

    max_scores_comb_long_names = np.array(np.copy(max_scores_comb_names_proc),dtype='|S500')
    max_scores_comb_long_names_slash = np.array(np.copy(max_scores_comb_names_proc),dtype='|S500')
    for i in range(0,len(max_scores_comb_names_proc)):
        for j in range(0,len(max_scores_comb_names_proc[0])):
            long_label = [get_long_label(ii,data) for ii in max_scores_comb_names_proc[i,j].split(',')]
            max_scores_comb_long_names[i,j] = ' + '.join(long_label[0:len(long_label)/2])+'\n+ '+' + '.join(long_label[len(long_label)/2::])
            max_scores_comb_long_names_slash[i,j] = ' \\\ '.join(long_label[0:len(long_label)])
            
    fig,ax = plt.subplots(figsize=(10,5))
    ax.bar(np.arange(0,10),np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]*100.,width=0.3,color='lightgrey',edgecolor='k',linewidth=0.5)
    xlims = ax.get_xlim()
    ax.hlines(y=score_vortex_only*100.,xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
    ax.set_ylim((min((np.min(np.sort(max_scores_proc.flatten())[::-1][0:10])-0.005)*100.,(score_vortex_only[0]-0.002)*100.),\
                 (np.max(np.sort(max_scores_proc.flatten())[::-1][0:10])+0.005)*100.))
    ax.set_xlim(xlims)
    ax.set_xticks(np.arange(0,10))
    ax.set_xticklabels(np.array([max_scores_comb_long_names[np.where(max_scores_proc==jj)][0] for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]]))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right",fontsize=8,
         rotation_mode="anchor")
    plt.grid(True,axis='y')
    plt.ylabel('Average prediction score on 10 models (%)')
    plt.tight_layout()
    plt.savefig(path_save_figs_ir+'best_combinations_separate_signals_10best.png',dpi=200)
    plt.close(fig)

    arr_labels = np.concatenate([[' \\\ '.join([get_long_label(name,data) for name in group_names[0][0].split(',')])],np.array([max_scores_comb_long_names_slash[np.where(max_scores_proc==jj)][0] for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]])])
    arr_scores = np.concatenate([['%.4f' %(score_vortex_only*100.)],['%.4f' %(score) for score in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]*100.]])
    
    fl_best_combs = open(path_save_figs_ir+'10_best_combinations.txt','w')
    fl_best_combs.write(' & '.join(['\makecell{'+arr_labels[ii]+' \\\ \\\ \\textcolor{red}{'+arr_scores[ii]+'}}' for ii in range(0,len(arr_labels))])+'\\\ \n')
    fl_best_combs.close()
    
    for jjj in range(0,10):
        print(np.array([max_scores_comb_long_names[np.where(max_scores_proc==jj)][0] for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]])[jjj]+' '+'%.3f' %(100.*np.sort(max_scores_proc.flatten())[::-1][0:10][::-1][jjj]))

    print('vortex params only '+'%.3f' %(score_vortex_only*100.))

    labels_best_vars = np.array(list(set(np.array([max_scores_comb_names_proc[np.where(max_scores_proc==jj)][0].split(',') \
                                                   for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]]).flatten())))

    nb_occ_best_scores = np.array([len(np.where(np.array([max_scores_comb_names_proc[np.where(max_scores_proc==jj)][0].split(',') \
                                                   for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]])==i)[0]) for i in labels_best_vars])
    
    nb_occ_allvars = np.array([len(np.where(np.array([max_scores_comb_names_proc[np.where(max_scores_proc==jj)][0].split(',') \
                                                   for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]])==i)[0]) for i in var_labels[1][1::]])

    avg_score_allvars = np.array([np.mean(max_scores_proc[0][np.where([i in comb.split(',') \
            for comb in np.array(max_scores_comb_names_proc[0])])[0]])-\
            np.mean(max_scores_proc[0][np.where([not i in comb.split(',') \
            for comb in np.array(max_scores_comb_names_proc[0])])[0]])\
            for i in var_labels[1][1::]])

    dtype_best_vars = [('name_var', 'S30'), ('nb_occur', int)]
    values_best_vars = [(labels_best_vars[i],nb_occ_best_scores[i]) for i in range(0,len(labels_best_vars))]
    best_vars = np.array(values_best_vars, dtype=dtype_best_vars)
    best_vars = np.sort(best_vars,order='nb_occur')[::-1]

    dtype_best_allvars = [('name_var', 'S30'), ('nb_occur', int)]
    values_best_allvars = [(list(set(np.concatenate(var_labels)))[i],nb_occ_allvars[i]) for i in range(0,len(var_labels[1][1::]))]
    best_allvars = np.array(values_best_allvars, dtype=dtype_best_allvars)
#    best_allvars = np.sort(best_allvars,order='nb_occur')[::-1]

    fig,ax = plt.subplots(figsize=(10,4))
    ax.bar(best_vars['name_var'],best_vars['nb_occur'],width=0.3,color='lightgrey',edgecolor='k',linewidth=0.5)
    xlims = ax.get_xlim()
    ax.set_ylim(0,np.max(best_vars['nb_occur'])+1)
    ax.set_xlim(xlims)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right",fontsize=6,
         rotation_mode="anchor")
    plt.grid(True,axis='y')
    plt.ylabel('Number of occurences among \nthe 10 best combinations')
    plt.tight_layout()
    plt.savefig(path_save_figs_ir+'best_variables_10_best_combs.png',dpi=200)
    plt.close(fig)
    
    arr_labels = [get_long_label(name,data) for name in best_vars['name_var']]
    arr_scores = [str(score) for score in best_vars['nb_occur']]
    fl_best_combs = open(path_save_figs_ir+'5_best_variables.txt','w')
    fl_best_combs.write(' & '.join([arr_labels[ii]+' (#'+arr_scores[ii]+')' for ii in range(0,len(arr_labels))])+'\\\ \n')
    fl_best_combs.close()
    
    if any([k in grp for grp in grps_plot_fig]):
        k_loc = np.where([k in grp for grp in grps_plot_fig])[0][0]
        ind_k_loc = np.where(grps_plot_fig[k_loc]==k)[0][0]
        cmap=mpl.cm.get_cmap('Reds')
        fig = figs_bs[k_loc]
        ax = axs_bs[k_loc]
        ax.plot(np.concatenate((score_vortex_only*100.,np.sort(max_scores_proc.flatten())[::-1][0:5][::-1]*100.)),'-s',c=cmap((float(ind_k_loc)+1)/len(grps_plot_fig[k_loc])),\
                label=var_0.split('_D')[1]+' (+'+'%.1f' %((np.sort(max_scores_proc.flatten())[::-1][0]-score_vortex_only)*100.)+'%)')
        fig = figs_bv[k_loc]
        ax = axs_bv[k_loc]
        
        ax.bar(np.arange(0,len(var_labels[1][1::]))+(ind_k_loc-\
               len(grps_plot_fig[k_loc])/2)/float(len(grps_plot_fig[k_loc])+1),\
                best_allvars['nb_occur'],width=1./(len(grps_plot_fig[k_loc])+2),\
                color=cmap((float(ind_k_loc)+1)/len(grps_plot_fig[k_loc])),edgecolor='k',linewidth=0.5,label=var_0.split('_D')[1])

        fig = figs_ms[k_loc]
        ax = axs_ms[k_loc]
        
        ax.bar(np.arange(0,len(var_labels[1][1::]))+(ind_k_loc-\
               len(grps_plot_fig[k_loc])/2)/float(len(grps_plot_fig[k_loc])+1),\
                avg_score_allvars,width=1./(len(grps_plot_fig[k_loc])+2),\
                color=cmap((float(ind_k_loc)+1)/len(grps_plot_fig[k_loc])),edgecolor='k',linewidth=0.5,label=var_0.split('_D')[1])


fs_leg=6
fs_lab=8
for fg in range(0,len(grps_plot_fig)):
    axs_bs[fg].set_xticklabels(['','Control','#5','#4','#3','#2','#1'])
    axs_bs[fg].legend(ncol=3,title='$V_{MAX}$ smoothing',loc='lower right',fontsize=fs_leg)
    axs_bs[fg].grid(True)
    ylims=axs_bs[fg].get_ylim()
    axs_bs[fg].set_ylim([ylims[0]-np.diff(ylims)/10.,ylims[1]])
    axs_bs[fg].set_xlabel('Combinations',fontsize=fs_lab)
    axs_bs[fg].set_ylabel('Prediction Sccore (%)',fontsize=fs_lab)
    axs_bs[fg].set_title(grps_names_long[fg],fontsize=fs_lab)
    plt.setp(axs_bs[fg].get_xticklabels(),fontsize=fs_lab)
    plt.setp(axs_bs[fg].get_yticklabels(),fontsize=fs_lab)
    figs_bs[fg].tight_layout()
    figs_bs[fg].savefig(path_save_figs+'all_score_improvements_'+grps_names[fg]+'.png',dpi=200)

    axs_bv[fg].set_xticks(np.arange(0,len(var_labels[1][1::])))
    axs_bv[fg].set_xticks(np.arange(0,len(var_labels[1][1::]))+0.5,minor=True)
    axs_bv[fg].set_yticks(np.arange(0,12,2))
    axs_bv[fg].set_xticklabels([get_long_label(name,data) for name in var_labels[1][1::]])
    axs_bv[fg].legend(ncol=3,title='$V_{MAX}$ smoothing',loc='upper right',fontsize=fs_leg)
    axs_bv[fg].grid(True,which='minor')
    axs_bv[fg].yaxis.grid(True)
    plt.setp(axs_bv[fg].get_xticklabels(),fontsize=fs_lab,rotation=45,ha="right",rotation_mode="anchor")
    plt.setp(axs_bv[fg].get_yticklabels(),fontsize=fs_lab)
    ylims=axs_bv[fg].get_ylim()
#    axs_bv[fg].set_xlabel('Variables',fontsize=fs_lab)
    axs_bv[fg].set_ylabel('Number of occurences among\n 10 best combinations',fontsize=fs_lab)
    axs_bv[fg].set_title(grps_names_long[fg],fontsize=fs_lab)
    figs_bv[fg].tight_layout()
    figs_bv[fg].savefig(path_save_figs+'all_best_vars_'+grps_names[fg]+'.png',dpi=200)

    axs_ms[fg].set_xticks(np.arange(0,len(var_labels[1][1::])))
    axs_ms[fg].set_xticklabels(var_labels[1][1::])
    axs_ms[fg].legend(ncol=3,title='$V_{MAX}$ smoothing',loc='lower right',fontsize=fs_leg)
    axs_ms[fg].grid(True)
    plt.setp(axs_ms[fg].get_xticklabels(),fontsize=fs_lab,rotation=45,ha="right",rotation_mode="anchor")
    plt.setp(axs_ms[fg].get_yticklabels(),fontsize=fs_lab)
    ylims=axs_ms[fg].get_ylim()
    axs_bv[fg].set_xlabel('X',fontsize=fs_lab)
    axs_ms[fg].set_ylabel('mean score with X - mean score without X',fontsize=fs_lab)
    axs_ms[fg].set_title(grps_names_long[fg],fontsize=fs_lab)
    figs_ms[fg].tight_layout()
    figs_ms[fg].savefig(path_save_figs+'all_vars_mean_score_'+grps_names[fg]+'.png',dpi=200)
    
    
#%%


print('plots generated, stats OK !')

