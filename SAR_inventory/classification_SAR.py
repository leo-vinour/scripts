# -*- coding: utf-8 -*-
"""
Created on Mon Nov 26 14:03:25 2018

@author: stage-legos
"""

import sys
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/scripts_python/')
sys.path.append('/home/datawork-cersat-public/project/shoc/scripts/model_analysis/')

import netCDF4 as nc4
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pds
from stats_functions import remove_nan_samples,make_classif
import os
import matplotlib.pyplot as plt
from data_plot_lib import make_cmap
import itertools as its
from data_process_lib import generate_output_file_netcdf
from extract_statistical_dataset import extract_statistical_dataset

cm_cyc = make_cmap(['k','darkslategrey','teal','darkturquoise',
                    'turquoise','paleturquoise','lightcyan','azure','ivory','gold','darkorange','orangered','firebrick','m','magenta'])


""" 

This is the main script for statistical processing of model image extracted data. \n

1st section : definition of functions, reading the input file with image data and defining additional variables,
making control plots of comparison with best-track data


"""


processing_name = 'mean_div_signal_for_fft_allfiles_3km'
file_list_SAR = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/recap_SAR_data_from_img_selected.nc'
outpath = '/home/datawork-cersat-public/project/shoc/SAR_stat_analysis/'+processing_name+'/'
path_out_proc = '/home/datawork-cersat-public/project/shoc/SAR_processing_leo/'+processing_name+'/'
path_save_figs = '/home/datawork-cersat-public/project/shoc/plots/plots_articles/sar_data/'
if not os.path.isdir(path_save_figs):
    os.system('mkdir -p '+path_save_figs)

data,exclude_IDs,radius_scaled,radial_profiles_scaled,radial_profiles_scaled_radius_wind,radius_vectors_km_scaled,windmaxs_distrib,rmw_distrib,yslps_1,avg_eye_wind\
 = extract_statistical_dataset(file_list_SAR,path_out_proc,type_data='SAR')

deal_outl = 1

lats_eye = np.array(data.VAR_VALUE[data.VAR_NAME == 'LAT'].tolist())


#%% Classification of SAR images with respect to int_shp value (i.e. asymetry) %%#
# Goal : try several classifiers and several groups of variables in order to determine the
# optimal classifier and the optimal group of variables in relation with the asymetry

varlist_0 = ['INT_RATE_D3H','INT_RATE_D6H','INT_RATE_D12H']
proc_names = ['COMP_D3H','COMP_D6H','COMP_D12H']

for k in range(0,len(varlist_0)):
    var_0 = varlist_0[k]
    
    print var_0
    
    proc_names[k]

    path_save_figs_ir = path_save_figs + proc_names[k] + '/'

    if not os.path.isdir(path_save_figs_ir):
        os.system('mkdir -p '+path_save_figs_ir)

    var_labels = [[var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD'],
                  [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_SHP','SHP_WN1','SHP_WN2','SHP_WN3','SHP_WN4','SHP_WN5','RANDOM'],
                  [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_RMW','RMW_WN1','RMW_WN2','RMW_WN3','RMW_WN4','RMW_WN5','RANDOM'],
                  [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_MW','MW_WN1','MW_WN2','MW_WN3','MW_WN4','MW_WN5','RANDOM'],
                  [var_0,'MAXWIND','RMW_AZIM_AVG','ABS_LAT','EYEWALL_GRAD','VAR_YSLP','YSLP_WN1','YSLP_WN2','YSLP_WN3','YSLP_WN4','YSLP_WN5','RANDOM']]

    suffix = ['vortex_params','random_combinations_5vars_shp','random_combinations_5vars_rmw','random_combinations_5vars_mw','random_combinations_5vars_yslp']

    inds_vars_classifiers = [np.array([np.arange(1,len(var_labels[0]))]),
                             np.array(list(its.combinations(np.arange(1,len(var_labels[1])),4))),
                             np.array(list(its.combinations(np.arange(1,len(var_labels[2])),4))),
                             np.array(list(its.combinations(np.arange(1,len(var_labels[3])),4))),
                             np.array(list(its.combinations(np.arange(1,len(var_labels[4])),4)))]

    out_files = [[','.join([var_labels[i][ii[iii]] for iii in range(0,len(ii))]) for ii in inds_vars_classifiers[i]] for i in range(0,len(var_labels))]

    group_names = [[','.join([var_labels[i][ii[iii]] for iii in range(0,len(ii))]) for ii in inds_vars_classifiers[i]] for i in range(0,len(var_labels))]

    threshold_maturity = [0.]

#%%
    if os.path.isfile(outpath+proc_names[k]+'/'+'classif_scores'+'_'+proc_names[k]+'.nc'):
        classif = False
    else:
        classif = True
    if classif :

        total_scores = []
        total_avg_classif_score = []
        total_avg_scores = []
        max_scores = []
        max_scores_comb_names = []
        average_scores_allcombs = []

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

                rnd_its = 5
                for rnd in range(0,rnd_its):
                    print(str(rnd+1)+'/'+str(rnd_its))

                    varlabs = np.copy(var_labels[j]).tolist()
                    t_mat = threshold_maturity[jj]
                    IDs_not_mature = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<t_mat)[0]
                    IDs_not_mature_max = np.where(np.array(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist())<np.max(threshold_maturity))[0]

                    

                    inds_del = IDs_not_mature
                    inds_del_max = IDs_not_mature_max
                    inds_del_2 = np.random.randint(0,len(data.VAR_VALUE[data.VAR_NAME=='MATURITY'].tolist()),len(inds_del_max)-len(inds_del))

                    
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

        classif_vars = [np.copy(np.array(max_scores)),np.copy(np.array(max_scores_comb_names)),np.copy(np.array(mean_score_vars_allmodels)),\
                        np.copy(np.array(total_avg_classif_score)),np.copy(np.array(total_scores)),\
                        np.copy(np.array(total_avg_scores)),np.copy(np.array(average_scores_allcombs))]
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

        [max_scores,max_scores_comb_names,mean_score_vars_allmodels,total_avg_classif_score,total_scores,total_avg_scores,average_scores_allcombs] = classif_vars

        dict_classif = {'max_scores':max_scores,'max_scores_comb_names':max_scores_comb_names,'mean_score_vars_allmodels':mean_score_vars_allmodels,\
                        'total_avg_classif_score':total_avg_classif_score,'total_scores':total_scores,\
                        'total_avg_scores':total_avg_scores,'average_scores_allcombs':average_scores_allcombs}
        pd_dict_classif = pds.DataFrame(data=[dict_classif])
        generate_output_file_netcdf(pd_dict_classif,outpath,proc_names[k],'classif_scores')

    else:

        nc = nc4.Dataset(outpath+proc_names[k]+'/'+'classif_scores'+'_'+proc_names[k]+'.nc','r')
        average_scores_allcombs = nc.variables['average_scores_allcombs'][:].squeeze()
        nc.close()
    
    score_vortex_only = average_scores_allcombs[0][~average_scores_allcombs[0].mask]
    
    best_combs = np.sort(average_scores_allcombs)[1::,::-1]
    max_scores = best_combs[:,0:20]
    max_scores_comb_names = [[group_names[1::][k][np.where(average_scores_allcombs[1::][k]==ii)[0][0]] for ii in max_scores[k]] for k in range(0,len(max_scores))]

    max_scores_proc = max_scores
    max_scores_comb_names_proc = max_scores_comb_names

    for ii in range(0,len(max_scores_proc)):
        if len(max_scores_proc[ii])<np.max([len(k) for k in max_scores_proc]):
            max_scores_proc[ii] = np.concatenate((max_scores_proc[ii],np.zeros(np.max([len(k) for k in max_scores_proc])-len(max_scores_proc[ii]))))
            max_scores_comb_names_proc[ii] = np.concatenate((max_scores_comb_names_proc[ii],\
                                      np.repeat('NONE',np.max([len(k) for k in max_scores_comb_names_proc])\
                                                -len(max_scores_comb_names_proc[ii]))))

    max_scores_proc = np.array([list(ii) for ii in max_scores_proc])
    max_scores_comb_names_proc = np.array([list(ii) for ii in max_scores_comb_names_proc])

    def get_long_label(var_short_name,data):
        if var_short_name=='NONE':
            return 'None'
        if var_short_name=='RANDOM':
            return 'Random'
        else:
            return data.VAR_LONG_NAME[data.VAR_NAME==var_short_name].values[0]

    max_scores_comb_long_names = np.array(np.copy(max_scores_comb_names_proc),dtype='|S100')
    for i in range(0,len(max_scores_comb_names_proc)):
        for j in range(0,len(max_scores_comb_names_proc[0])):
            long_label = [get_long_label(ii,data) for ii in max_scores_comb_names_proc[i,j].split(',')]
            max_scores_comb_long_names[i,j] = ' + '.join(long_label[0:len(long_label)/2])+'\n+ '+' + '.join(long_label[len(long_label)/2::])
    fig,ax = plt.subplots(figsize=(10,5))
    ax.bar([max_scores_comb_long_names[np.where(max_scores_proc==jj)][0] for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]],
                                  np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]*100.,width=0.3,color='lightgrey',edgecolor='k',linewidth=0.5)
    xlims = ax.get_xlim()
    ax.hlines(y=score_vortex_only*100.,xmin=xlims[0],xmax=xlims[1],color='k',lw=2.5)
    ax.set_ylim((min((np.min(np.sort(max_scores_proc.flatten())[::-1][0:10])-0.005)*100.,(score_vortex_only[0]-0.002)*100.),\
                 (np.max(np.sort(max_scores_proc.flatten())[::-1][0:10])+0.005)*100.))
    ax.set_xlim(xlims)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right",fontsize=6,
         rotation_mode="anchor")
    plt.grid(True,axis='y')
    plt.ylabel('Average prediction score on 10 models (%)')
    plt.tight_layout()
    plt.savefig(path_save_figs_ir+'best_combinations_separate_signals_10best.png',dpi=200)
    plt.close(fig)

    for jjj in range(0,10):
        print(np.array([max_scores_comb_long_names[np.where(max_scores_proc==jj)][0] for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]])[jjj]+' '+'%.3f' %(100.*np.sort(max_scores_proc.flatten())[::-1][0:10][::-1][jjj]))

    print('vortex params only '+'%.3f' %(score_vortex_only*100.))

    labels_best_vars = np.array(list(set(np.array([max_scores_comb_names_proc[np.where(max_scores_proc==jj)][0].split(',') \
                                                   for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]]).flatten())))

    nb_occ_best_scores = np.array([len(np.where(np.array([max_scores_comb_names_proc[np.where(max_scores_proc==jj)][0].split(',') \
                                                   for jj in np.sort(max_scores_proc.flatten())[::-1][0:10][::-1]])==i)[0]) for i in labels_best_vars])

    dtype_best_vars = [('name_var', 'S30'), ('nb_occur', int)]

    values_best_vars = [(labels_best_vars[i],nb_occ_best_scores[i]) for i in range(0,len(labels_best_vars))]

    best_vars = np.array(values_best_vars, dtype=dtype_best_vars)

    best_vars = np.sort(best_vars,order='nb_occur')[::-1]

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


#%%
    
print('plots generated, stats OK !')
