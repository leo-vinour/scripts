#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jun  4 13:18:20 2019

@author: lvinour
"""

import numpy as np
import matplotlib.pyplot as plt
from basic_functions import mask2nan
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
import scipy as scp
import sklearn.model_selection as msl
import sklearn.discriminant_analysis as dan
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier,KernelDensity
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

#import sklearn.neighbors as nbr
from sklearn.preprocessing import MinMaxScaler
#from sklearn.metrics import accuracy_score
import matplotlib as mpl


def remove_nan_samples(varlist):
    
    """ keep only samples where none variable is NaN """
    nan_ind = np.zeros(len(varlist[0]))
    for var in varlist :
        if np.array(var).dtype in [np.dtype('float32'),np.dtype('float64')]:
            nan_ind[np.isnan(var)]=1
    varlist_out = [np.array(var)[nan_ind==0] for var in varlist]
    return nan_ind,varlist_out

def cmp_bootstrap_interval(array_bs,stat='median',kwargs_stat={}):
    
    stats = []
    
    if isinstance(array_bs,np.ma.MaskedArray):
        array_bs = mask2nan(array_bs)
    
    for bs in array_bs:
        if stat=='median':
            stats.append(np.nanmedian(bs,**kwargs_stat))
        elif stat=='mean':
            stats.append(np.nanmean(bs,**kwargs_stat))
    stats = np.array(stats)[~np.isnan(np.array(stats))]
    bs_conf_interval = list(scp.stats.t.interval(0.95,len(np.array(stats))-1, loc=np.nanmean(np.array(stats)), scale=scp.stats.sem(np.array(stats))))
    if bs_conf_interval == [np.nan,np.nan]:
        bs_conf_interval = [np.nanmean(np.array(stats)),np.nanmean(np.array(stats))]
    return np.nanmean(np.array(stats)),bs_conf_interval

def do_pca(varlist,var_ncomp=0):
    """ Standardize the data """
    varlist_std = StandardScaler().fit_transform(varlist)
    
    # fit PCA on standardized data
    if (var_ncomp == 0):
        pca = PCA()
    else:
        pca = PCA(n_components=var_ncomp)
    pca.fit(varlist_std)
    return varlist_std,pca
    
def draw_vector(v0, v1, ax=None):
    ax = ax or plt.gca()
    arrowprops=dict(arrowstyle='->',
                    linewidth=2,
                    shrinkA=0, shrinkB=0)
    ax.annotate('', v1, v0, arrowprops=arrowprops)


# make the classes

def make_classes(var,dvar):
    var_classed = np.copy(var)
    val = np.min(var)
    while val<=np.max(var):
        var_classed[(var>=val)&(var<val+dvar)]=np.floor(val+dvar/2)
        val+=dvar
    return var_classed
        


def make_meshgrid(x, y, h=.02):
    """Create a mesh of points to plot in

    Parameters
    ----------
    x: data to base x-axis meshgrid on
    y: data to base y-axis meshgrid on
    h: stepsize for meshgrid, optional

    Returns
    -------
    xx, yy : ndarray
    """
    x_min, x_max = x.min() - 1, x.max() + 1
    y_min, y_max = y.min() - 1, y.max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    return xx, yy


def plot_contours(ax, clf, xx, yy, **params):
    """Plot the decision boundaries for a classifier.

    Parameters
    ----------
    ax: matplotlib axes object
    clf: a classifier
    xx: meshgrid ndarray
    yy: meshgrid ndarray
    params: dictionary of params to pass to contourf, optional
    """
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    out = ax.contourf(xx, yy, Z, **params)
    out = ax.contour(xx, yy, Z, colors='k', linewidths=0.5)
    return out

def cmp_pdf_crossval(sig,x_grid=[],bw_vals = np.logspace(-5.,1.,100),cv=20):
    if x_grid==[]:
        x_grid=np.linspace(sig.min(),sig.max(),len(sig))
    grid = msl.GridSearchCV(KernelDensity(),
                    {'bandwidth': bw_vals},
                    cv=cv) # 20-fold cross-validation
    grid.fit(sig[:, None])
    kde = grid.best_estimator_
    pdf = np.exp(kde.score_samples(x_grid[:, None]))
    return pdf,kde.bandwidth


def plot_data(lda, var, y, y_pred, rmv_center_classes,lims,varname,noplot=False):
#
#    if fig_index == 1:
#        plt.title('Linear Discriminant Analysis')
#        plt.ylabel('Data with\n fixed covariance')
#    elif fig_index == 2:
#        plt.title('Quadratic Discriminant Analysis')
#    elif fig_index == 3:
#        plt.ylabel('Data with\n varying covariances')

    tp = (y == y_pred)  # True Positive
    tps = [tp[y==ii] for ii in set(y)]
    Xs = [var[y==ii] for ii in set(y)]
    Xs_tp = [Xs[ii][tps[ii]] for ii in range(0,len(tps))]
    Xs_fp = [Xs[ii][~tps[ii]] for ii in range(0,len(tps))]                
    accuracy_scores = []
    accuracy_scores.extend([float(len(Xs_tp[0][:, 0]))/(len(Xs_tp[0][:, 0])+len(Xs_fp[0][:, 0]))])
    accuracy_scores.extend([float(len(Xs_tp[1][:, 0]))/(len(Xs_tp[1][:, 0])+len(Xs_fp[1][:, 0]))])
    if not rmv_center_classes:
        accuracy_scores.extend([float(len(Xs_tp[2][:, 0]))/(len(Xs_tp[2][:, 0])+len(Xs_fp[2][:, 0]))])
    accuracy_scores.extend([np.mean(np.array(accuracy_scores))])

    if not noplot:
        splot = plt.subplot()
    # class 0: dots
        plt.scatter(Xs_tp[0][:, 0], Xs_tp[0][:, 1], marker='.', color='red')#,label=varname+'<'+'%.3f' %(lims[1][1])+', accuracy='+'%.3f' %(float(len(Xs_tp[0][:, 0]))/(len(Xs_tp[0][:, 0])+len(Xs_fp[0][:, 0]))))
        plt.scatter(Xs_fp[0][:,0],Xs_fp[0][:,1],marker='o',s=80,color='darkred',alpha=0.2)# dark blue
        plt.scatter(Xs_fp[0][:, 0], Xs_fp[0][:, 1], marker='x',
                s=20, color='darkred')  # dark red

    # class 1: dots
        plt.scatter(Xs_tp[1][:, 0], Xs_tp[1][:, 1], marker='.', color='blue')#,label=varname+'>'+'%.3f' %(lims[0][0])+', accuracy='+'%.3f' %(float(len(Xs_tp[1][:, 0]))/(len(Xs_tp[1][:, 0])+len(Xs_fp[1][:, 0]))))
        plt.scatter(Xs_fp[1][:,0],Xs_fp[1][:,1],marker='o',s=80,color='darkblue',alpha=0.2)# dark blue
        plt.scatter(Xs_fp[1][:, 0], Xs_fp[1][:, 1], marker='x',
                s=20, color='darkblue')

    # class 2: dots
        if not rmv_center_classes:
            plt.scatter(Xs_tp[2][:, 0], Xs_tp[2][:, 1], marker='.', color='green')# ,label='Class 2, accuracy='+'%.3f' %(float(len(Xs_tp[2][:, 0]))/(len(Xs_tp[2][:, 0])+len(Xs_fp[2][:, 0]))))
            plt.scatter(Xs_fp[2][:, 0], Xs_fp[2][:, 1], marker='x',
                    s=20, color='darkgreen')  # dark blue


        # class 0 and 1 : areas
        nx, ny = 200, 100
        x_min, x_max = plt.xlim()
        y_min, y_max = plt.ylim()
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, nx),
                             np.linspace(y_min, y_max, ny))
        Z = lda.predict_proba(np.c_[xx.ravel(), yy.ravel()])
        Z0 = Z[:,0]
        Z1 = Z[:,1]
        #Z2 = Z[:,2]
        Z = Z[:, 1].reshape(xx.shape)
        Z0 = Z0.reshape(xx.shape)
        Z1 = Z1.reshape(xx.shape)
        #Z2 = Z2.reshape(xx.shape)
        plt.pcolormesh(xx, yy, Z0, cmap='red_blue_classes',
                       norm=mpl.colors.Normalize(0., 1.), zorder=0)
        plt.contour(xx, yy, Z0, [0.5], linewidths=2., colors='white')
        plt.contour(xx, yy, Z1, [0.5], linewidths=2., colors='white')
        #plt.contour(xx, yy, Z2, [0.5], linewidths=2., colors='white')
    
    
        # means
        plt.plot(lda.means_[0][0], lda.means_[0][1],
                 'o', color='lightgrey', markersize=15, markeredgecolor='k',alpha=0.7)
        plt.plot(lda.means_[1][0], lda.means_[1][1],
                 'o', color='lightgrey', markersize=15, markeredgecolor='k',alpha=0.7)
        if not rmv_center_classes:
            plt.plot(lda.means_[2][0], lda.means_[2][1],
                     'o', color='lightgrey', markersize=15, markeredgecolor='k',alpha=0.7)
    else:
        splot=None

    return splot, accuracy_scores


def plot_ellipse(splot, mean, cov, color):
    v, w = scp.linalg.eigh(cov)
    u = w[0] / scp.linalg.norm(w[0])
    angle = np.arctan(u[1] / u[0])
    angle = 180 * angle / np.pi  # convert to degrees
    # filled Gaussian at 2 standard deviation
    ell = mpl.patches.Ellipse(mean, 2 * v[0] ** 0.5, 2 * v[1] ** 0.5,
                              180 + angle, facecolor=color,
                              edgecolor='black', linewidth=2)
    ell.set_clip_box(splot.bbox)
    ell.set_alpha(0.2)
    splot.add_artist(ell)
    splot.set_xticks(())
    splot.set_yticks(())

def plot_lda_cov(lda, splot, rmv_center_classes):
    plot_ellipse(splot, lda.means_[0], lda.covariance_, 'red')
    plot_ellipse(splot, lda.means_[1], lda.covariance_, 'blue')
    if not rmv_center_classes:
        plot_ellipse(splot, lda.means_[2], lda.covariance_, 'green')

def plot_qda_cov(qda, splot, rmv_center_classes):
    plot_ellipse(splot, qda.means_[0], qda.covariance_[0], 'red')
    plot_ellipse(splot, qda.means_[1], qda.covariance_[1], 'blue')
    if not rmv_center_classes:
        plot_ellipse(splot, qda.means_[2], qda.covariance_[1], 'green')

def make_classif(varlist,var_labels,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers,file_out=None,deal_outl=False, \
                 classif_groups='amplitude',class_type='nb_samples',model_names=['Linear','LinearSVC','Poly','Gaussian'],n_classes=3, \
                 fracs=[0.,0.33,0.66,1.],rmv_center_classes=True,cmap_classes='coolwarm',class_up=5.,bootstrap=True,n_bootstraps=2, \
                 dim_reduc=None,nb_comp_pca=0,make_plots=True):
    #varlist,var_labels,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers,file_out,deal_outl,classif_groups,
    #class_type,model_names,n_classes,fracs,rmv_center_classes,cmap_classes,class_up,bootstrap,n_bootstraps,dim_reduc,nb_comp_pca,
    #make_plots = varlist,varlabs,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers[j],out_files[j],False,
    #'amplitude','fraction',['Linear','Gaussian'],3,[0.,0.33,0.66,1.],True,'coolwarm',class_up,bs,n_bs,None,0,True
    
    """ 
    This function performs classifications of several variables w.r.t. other variables. The classification is performed with Support 
    Vector Machines (SVMs) from sklearn package. Several options allow several types of classification.
    
    Inputs : 
    
    - varlist = total list of variables
    
    - var_labels = short labels of variables
    
    - long var_label_plots = labels of variables for plots
    
    - imgIDs = IDs of the images
    
    - outpath = path for saving outputs
    
    - inds_vars_classif = indices  (i.e. position in varlist) of variables to classify. ex: [0,1,2]
    
    - inds_var_delete = indices (i.e. position in varlist) of variables to be ignored for classification of each variable. ex: 
    [[0,1],[0,1],[2,3]]
    
    - deal_outl (optional, default=False) = option for removing outlying samples. If False, no sample is removed. Else, list 
    indices of samples to remove (ex: [64,73])
    
    - classif_groups (optional, default='amplitude') = type of classification to perform. If classif_groups = 'amplitude', the 
    classification is operated automatically by creating classes based on the variable values (i.e. quantiles). Else, provide 
    the IDs of the samples composing each class. Ex: [['S1A...','S1B...','RS2...'],['S1B...','RS2...','RS2...']]
    
    - model_names = name(s) of statistical model(s) to use for classification. Choice amongst ['Linear','LinearSVC','Poly','Gaussian']
    which are all SVMs with linear or non-linear Kernel (see sklearn documentation). optional, default is the 4 models

    - n_classes (optional, default=3) = number of classes to create originally, integer
    
    - fracs = classes repartition only for classif_groups='amplitude'. Provide an array of length (n_classes+1) containing the
    fractions of repartition of each quantile (ex: for n_classes=3, fracs=[0,0.33,0.66,1] (default value, i.e. equal repartition) or 
    fracs=[0,0.25,0.75,1] (middle contains more samples). It is advised to chose equally spaced quantiles if rmv_center_classes=True
    
    - rmv_center_classes (optional, default=True) = option for removing middle classes and keep only extremum classes. This option 
    performs 1-D classification (i.e. 2 classes) based on minima and maxima values. Useful to separate the extrema of a variable in 
    priority
    
    - cmap_classes (optional,default='coolwarm') = colormap for the plots of class separation"""


    varlist = varlist.copy()
    nan_ind,varlist_nonan_orig = remove_nan_samples(varlist.copy())
    imgIDs_nonan = imgIDs[nan_ind==0]

    if deal_outl != False:
        varlist_nonan_orig = np.delete(varlist_nonan_orig,deal_outl,1)
        imgIDs_nonan = np.delete(imgIDs_nonan,deal_outl,0)

    accuracy_scores = []

    print('starting iterations over combinations (#'+str(len(inds_vars_classif))+')\n')
    for ii in range(0,len(inds_vars_classif)):
        #print ii
        classes_asym = varlist_nonan_orig[inds_vars_classif[ii]]*0.

        if class_type == 'fraction':
            if classif_groups == 'amplitude':
                for iii in range(0,n_classes):
                    inds = np.where((varlist_nonan_orig[inds_vars_classif[ii]] > np.quantile(varlist_nonan_orig[inds_vars_classif[ii]],fracs[iii])) & \
                                (varlist_nonan_orig[inds_vars_classif[ii]] <= np.quantile(varlist_nonan_orig[inds_vars_classif[ii]],fracs[iii+1])))[0]
                    classes_asym[inds] = iii
                type_classif = 'amplitude-'+'-'.join([str(f) for f in fracs[1:-1]])+'-'+str(n_classes)+'cl'
    
            else:
                for iii in range(0,n_classes):
                    inds = [np.where(imgIDs_nonan == k)[0] for k in classif_groups[iii] if len(np.where(imgIDs_nonan == k)[0])!=0]
                    inds = np.array([k[0] for k in inds])
                    classes_asym[inds] = iii
                type_classif = 'chosen-groups-'+str(n_classes)+'cl'
        elif class_type == 'nb_samples':
            classes_asym+=1.
            inds_0 = np.where(varlist_nonan_orig[inds_vars_classif[ii]] > class_up)[0]
            inds_1 = varlist_nonan_orig[inds_vars_classif[ii]].argsort()[:len(inds_0)]
            classes_asym[inds_0] = 0
            classes_asym[inds_1] = 2.
            type_classif = 'nb-samples-'+str('above-'+str(int(class_up))+'-'+str(n_classes)+'cl')

        inds_classes = np.array([np.where(classes_asym==iii)[0] for iii in list(set(classes_asym))])
        
        if bootstrap:
            n_iter = np.min(np.array([len(np.where(classes_asym==k)[0]) for k in list(set(classes_asym))]))
            scores_classif = []
            #print n_iter/n_bootstraps
            #print('starting bootstrap iterations (#'+str(n_iter/n_bootstraps)+')\n')
            for jj in range(1,n_iter/n_bootstraps):
                inds_delete = []
                for k in range(0,len(inds_classes)):
                    inds_delete.extend(inds_classes[k][np.arange((jj-1)*n_bootstraps,(jj)*n_bootstraps)])
                varlist_bootstrap = np.delete(varlist_nonan_orig,inds_delete,1)
                classes_asym_bootstrap = np.delete(classes_asym,inds_delete)


                if rmv_center_classes == True:
                    type_classif_bs = type_classif+'-no-mid-classes'
                    inds_med = np.where((classes_asym_bootstrap != 0) & (classes_asym_bootstrap != n_classes-1))[0]
                    varlist_bs = np.delete(varlist_bootstrap,inds_med,1)
                    classes_asym_bs = np.delete(classes_asym_bootstrap,inds_med,0)
        #        else:
        #            type_classif_bootstrap = type_classif
                
                varlist_nonan_classif = np.array(varlist_bs)[np.array(inds_vars_classifiers[ii])]
                var_labels_classif = np.array(var_labels)[np.array(inds_vars_classifiers[ii])]
                var_labels_plots_classif = np.array(var_labels_plots)[np.array(inds_vars_classifiers[ii])]
            
                if file_out == None:
                    outpath_plots = outpath+'plots/'+'Classification/'+'-'.join(var_labels_classif)+'_vs_'+var_labels[inds_vars_classif[ii]]+'_'+type_classif_bs+'/'
                elif type(file_out)==list:
                    outpath_plots = outpath+'plots/'+'Classification/'+file_out[ii]+'_vs_'+var_labels[inds_vars_classif[ii]]+'_'+type_classif_bs+'/'
                else:
                    outpath_plots = outpath+'plots/'+'Classification/'+file_out+'_vs_'+var_labels[inds_vars_classif[ii]]+'_'+type_classif_bs+'/'
                if not os.path.isdir(outpath_plots):
                    os.system('mkdir -p '+outpath_plots)
            
                # Load data
                X, y = varlist_nonan_classif.transpose(),classes_asym_bs
            #                print(X.shape)
            #                print(y.shape)
                lims = [[np.min(varlist_bs[0][y==0]),np.max(varlist_bs[0][y==0])],
                        [np.min(varlist_bs[0][y==2]),np.max(varlist_bs[0][y==2])]]


                if dim_reduc=='pca':
                    X_std,pca = do_pca(X)
                
                    
                    X = X_std
                    
                    """ plot Cumulative Explained Variance """
                    
                    if jj==1:
                        fig = plt.figure()
                        plt.bar(np.arange(0,len(pca.components_)),pca.explained_variance_ratio_*100,color='y',label = 'Individual')
                        plt.plot(np.arange(0,len(pca.components_)),np.cumsum(pca.explained_variance_ratio_)*100,label = 'Cumulative')
                        plt.xticks(np.arange(0,len(pca.components_)),[str(i) for i in np.arange(0,len(pca.components_))])
                        plt.xlabel('Components')
                        plt.ylabel('Explained Variance (percentage)')
                        plt.legend()
                        plt.savefig(outpath_plots+'pca_components_'+var_labels[inds_vars_classif[ii]]+'.png')
                        plt.close(fig)
                    if nb_comp_pca>0:
                        print('explained variance : '+str(np.cumsum(pca.explained_variance_ratio_)[nb_comp_pca]*100)+'%')
                        X_reduc = pca.fit_transform(X)[:,0:nb_comp_pca]
                    else:
                        X_reduc = pca.fit_transform(X)[:,0:np.max(np.where(np.cumsum(pca.explained_variance_ratio_)*100>80)[0])]
                        print('number of components :  '+str(np.max(np.where(np.cumsum(pca.explained_variance_ratio_)*100>80)[0])))

                    var = X_reduc

                elif dim_reduc=='lda':
                    # Standardize data
                    sc = MinMaxScaler()
                    X = sc.fit_transform(X) # Scale data between 0 and 1
                    sc = StandardScaler()
                    X = sc.fit_transform(X) # Scale data between 0 and 1
            
                    """ Maximize Class Separation with Linear Discriminant Analysis """
            #        try:
            #            maximizer = dan.LinearDiscriminantAnalysis(solver='eigen',n_components=2)
            #            X_reduc = maximizer.fit_transform(X,y)
            #            if np.mean(X_reduc)<=10**(-4):
            #                X_reduc*=10**(np.mean(np.abs(np.log10(np.abs(X_reduc)))))
            #        except:
                    maximizer = dan.LinearDiscriminantAnalysis(solver='svd',n_components=2)
                    X_reduc = maximizer.fit_transform(X,y)
                    if rmv_center_classes:
                        var = np.c_[X[:,0],X_reduc]
                    else:
                        var = X_reduc        
        
                    dtype = [('varname','|S102'),('coef','float64'),('abs_coef','float64')]
                    values = [(var_labels_plots_classif[iii],maximizer.coef_[0][iii],-np.abs(maximizer.coef_[0][iii])) for iii in range(0,len(var_labels_classif))]
                    var_coefs = np.array(values,dtype=dtype)
                    var_coefs = np.sort(var_coefs,order='abs_coef')
                    file_coefs = open(outpath_plots+'coefs_LDA_variables.txt','w')
                    [file_coefs.write(var_coefs[iii][0]+' : '+'%.4f' %var_coefs[iii][1]+'\n   ----  \n') for iii in range(0,len(var_coefs))]
                    file_coefs.close()
                # #############################################################################
                # Plot functions



                    #X_train, X_test, y_train, y_test = msl.train_test_split(var, y, train_size=0.75, random_state=0, stratify=y)
                    #X_train,X_test,y_train,y_test = X_train.squeeze(),X_test.squeeze(),y_train.squeeze(),y_test.squeeze()
                    lda = dan.LinearDiscriminantAnalysis(solver="svd", store_covariance=True)
                    y_pred = lda.fit(var, y).predict(var)        
                    """ Plot with ellipses """
                    cmap = mpl.colors.LinearSegmentedColormap(
                        'red_blue_classes',
                        {'blue': [(0, 1, 1), (1, 0.7, 0.7)],
                         'green': [(0, 0.7, 0.7), (1, 0.7, 0.7)],
                         'red': [(0, 0.7, 0.7), (1, 1, 1)]})
                    plt.cm.register_cmap(cmap=cmap)
                    if (jj==1) & (make_plots):
                
                        plt.figure(figsize=(5, 5), facecolor='white')
                        plt.suptitle('Linear Discriminant Analysis',
                                     y=0.98, fontsize=15)
                
                        splot,accuracy_score = plot_data(lda, var, y, y_pred, rmv_center_classes,lims,var_labels[inds_vars_classif[ii]])
                        plot_lda_cov(lda, splot, rmv_center_classes)
                        plt.axis('tight')
                        #plt.legend(fontsize='xx-large')
                #        # Quadratic Discriminant Analysis
                #        qda = dan.QuadraticDiscriminantAnalysis(store_covariance=True)
                #        y_pred = qda.fit(var, y).predict(var)
                #        splot = plot_data(qda, var, y, y_pred, rmv_center_classes, fig_index=2)
                #        plot_qda_cov(qda, splot, rmv_center_classes)
                        #plt.legend(fontsize='large',loc='lower left')
                #        plt.axis('tight')
                        plt.tight_layout()
                        plt.subplots_adjust(top=0.92)
                        plt.savefig(outpath_plots+'scatter_classes_'+var_labels[inds_vars_classif[ii]]+'_ellipses.png',dpi=200)
                    #plt.close(fig)
                #print('Classification complete, graphs saved to '+outpath_plots)
                else:
                    var = X

                names = ["Nearest Neighbors", "Linear SVM", "RBF SVM", "Gaussian Process",
                         "Decision Tree", "Random Forest", "Neural Net", "AdaBoost",
                         "Naive Bayes", "QDA"]
                
                classifiers = [
                    KNeighborsClassifier(3),
                    SVC(kernel="linear", C=0.025),
                    SVC(gamma=2, C=1),
                    GaussianProcessClassifier(1.0 * RBF(1.0)),
                    DecisionTreeClassifier(max_depth=5),
                    RandomForestClassifier(max_depth=5, n_estimators=10, max_features=1),
                    MLPClassifier(alpha=1, max_iter=1000),
                    AdaBoostClassifier(),
                    GaussianNB(),
                    QuadraticDiscriminantAnalysis()]
                #print np.mean(msl.cross_validate(lda,var,y,cv=6)['test_score'])
                scores_classif_all_classifiers = [np.mean(msl.cross_validate(classifiers[iii],var,y,cv=6)['test_score']) for iii in range(0,len(classifiers))]
                scores_classif.append(scores_classif_all_classifiers)
        #        y_pred_LDA_postLDA = msl.cross_val_predict(lda,var,y,cv=6)
            
            bs_scores_classif = np.mean(np.array(scores_classif),axis=0)
            bs_stds_classif = np.std(np.array(scores_classif),axis=0)
            accuracy_scores.append([names,bs_scores_classif,bs_stds_classif])

        else:

            if rmv_center_classes == True:
                type_classif = type_classif+'-no-mid-classes'
                inds_med = np.where((classes_asym != 0) & (classes_asym != n_classes-1))[0]
                varlist_nonan = np.delete(varlist_nonan_orig,inds_med,1)
                classes_asym = np.delete(classes_asym,inds_med,0)
    #        else:
    #            type_classif = type_classif

            varlist_nonan_classif = np.array(varlist_nonan)[np.array(inds_vars_classifiers[ii])]
            var_labels_classif = np.array(var_labels)[np.array(inds_vars_classifiers[ii])]
            var_labels_plots_classif = np.array(var_labels_plots)[np.array(inds_vars_classifiers[ii])]

            if file_out == None:
                outpath_plots = outpath+'plots/'+'Classification/'+'-'.join(var_labels_classif)+'_vs_'+var_labels[inds_vars_classif[ii]]+'_'+type_classif+'/'
            elif type(file_out)==list:
                outpath_plots = outpath+'plots/'+'Classification/'+file_out[ii]+'_vs_'+var_labels[inds_vars_classif[ii]]+'_'+type_classif+'/'
            else:
                outpath_plots = outpath+'plots/'+'Classification/'+file_out+'_vs_'+var_labels[inds_vars_classif[ii]]+'_'+type_classif+'/'
            if not os.path.isdir(outpath_plots):
                os.system('mkdir -p '+outpath_plots)

            # Load data
            X, y = varlist_nonan_classif.transpose(),classes_asym
        #                print(X.shape)
        #                print(y.shape)
            lims = [[np.min(varlist_nonan[0][y==0]),np.max(varlist_nonan[0][y==0])],
                    [np.min(varlist_nonan[0][y==2]),np.max(varlist_nonan[0][y==2])]]

            if dim_reduc=='pca':
                X_std,pca = do_pca(X)
                
                X = X_std
                
                """ plot Cumulative Explained Variance """
                
                fig = plt.figure()
                plt.bar(np.arange(0,len(pca.components_)),pca.explained_variance_ratio_*100,color='y',label = 'Individual')
                plt.plot(np.arange(0,len(pca.components_)),np.cumsum(pca.explained_variance_ratio_)*100,label = 'Cumulative')
                plt.xticks(np.arange(0,len(pca.components_)),[str(i) for i in np.arange(0,len(pca.components_))])
                plt.xlabel('Components')
                plt.ylabel('Explained Variance (percentage)')
                plt.legend()
                plt.savefig(outpath_plots+'pca_components_'+var_labels[inds_vars_classif[ii]]+'.png')
                plt.close(fig)
                if nb_comp_pca>0:
                    print('explained variance : '+str(np.cumsum(pca.explained_variance_ratio_)[nb_comp_pca]*100)+'%')
                    X_reduc = pca.fit_transform(X)[:,0:nb_comp_pca]
                else:
                    X_reduc = pca.fit_transform(X)[:,0:np.max(np.where(np.cumsum(pca.explained_variance_ratio_)*100>80)[0])]
                    print('number of components :  '+str(np.max(np.where(np.cumsum(pca.explained_variance_ratio_)*100>80)[0])))

                var = X_reduc

            elif dim_reduc=='lda':
                # Standardize data
                sc = MinMaxScaler()
                X = sc.fit_transform(X) # Scale data between 0 and 1
                sc = StandardScaler()
                X = sc.fit_transform(X) # Scale data between 0 and 1
        
                """ Maximize Class Separation with Linear Discriminant Analysis """
        #        try:
        #            maximizer = dan.LinearDiscriminantAnalysis(solver='eigen',n_components=2)
        #            X_reduc = maximizer.fit_transform(X,y)
        #            if np.mean(X_reduc)<=10**(-4):
        #                X_reduc*=10**(np.mean(np.abs(np.log10(np.abs(X_reduc)))))
        #        except:
                maximizer = dan.LinearDiscriminantAnalysis(solver='svd',n_components=2)
                X_reduc = maximizer.fit_transform(X,y)
                if rmv_center_classes:
                    var = np.c_[X[:,0],X_reduc]
                else:
                    var = X_reduc        
    
                dtype = [('varname','|S102'),('coef','float64'),('abs_coef','float64')]
                values = [(var_labels_plots_classif[iii],maximizer.coef_[0][iii],-np.abs(maximizer.coef_[0][iii])) for iii in range(0,len(var_labels_classif))]
                var_coefs = np.array(values,dtype=dtype)
                var_coefs = np.sort(var_coefs,order='abs_coef')
                file_coefs = open(outpath_plots+'coefs_LDA_variables.txt','w')
                [file_coefs.write(var_coefs[iii][0]+' : '+'%.4f' %var_coefs[iii][1]+'\n   ----  \n') for iii in range(0,len(var_coefs))]
                file_coefs.close()
            # #############################################################################
            # Plot functions



                #X_train, X_test, y_train, y_test = msl.train_test_split(var, y, train_size=0.75, random_state=0, stratify=y)
                #X_train,X_test,y_train,y_test = X_train.squeeze(),X_test.squeeze(),y_train.squeeze(),y_test.squeeze()
                lda = dan.LinearDiscriminantAnalysis(solver="svd", store_covariance=True)
                y_pred = lda.fit(var, y).predict(var)        
                """ Plot with ellipses """
                cmap = mpl.colors.LinearSegmentedColormap(
                    'red_blue_classes',
                    {'blue': [(0, 1, 1), (1, 0.7, 0.7)],
                     'green': [(0, 0.7, 0.7), (1, 0.7, 0.7)],
                     'red': [(0, 0.7, 0.7), (1, 1, 1)]})
                plt.cm.register_cmap(cmap=cmap)
                if make_plots:
            
                    plt.figure(figsize=(5, 5), facecolor='white')
                    plt.suptitle('Linear Discriminant Analysis',
                                 y=0.98, fontsize=15)
            
                    splot,accuracy_score = plot_data(lda, var, y, y_pred, rmv_center_classes,lims,var_labels[inds_vars_classif[ii]])
                    plot_lda_cov(lda, splot, rmv_center_classes)
                    plt.axis('tight')
                    #plt.legend(fontsize='xx-large')
            #        # Quadratic Discriminant Analysis
            #        qda = dan.QuadraticDiscriminantAnalysis(store_covariance=True)
            #        y_pred = qda.fit(var, y).predict(var)
            #        splot = plot_data(qda, var, y, y_pred, rmv_center_classes, fig_index=2)
            #        plot_qda_cov(qda, splot, rmv_center_classes)
                    #plt.legend(fontsize='large',loc='lower left')
            #        plt.axis('tight')
                    plt.tight_layout()
                    plt.subplots_adjust(top=0.92)
                    plt.savefig(outpath_plots+'scatter_classes_'+var_labels[inds_vars_classif[ii]]+'_ellipses.png',dpi=200)
                #plt.close(fig)
            #print('Classification complete, graphs saved to '+outpath_plots)
            else:
                #print 'Coucou !'+str(X.shape)+', '+str(y.shape)
                var = X

            names = ["Nearest Neighbors", "Linear SVM", "RBF SVM", "Gaussian Process",
                     "Decision Tree", "Random Forest", "Neural Net", "AdaBoost",
                     "Naive Bayes", "QDA"]
            
            classifiers = [
                KNeighborsClassifier(3),
                SVC(kernel="linear", C=0.025),
                SVC(gamma=2, C=1),
                GaussianProcessClassifier(1.0 * RBF(1.0)),
                DecisionTreeClassifier(max_depth=5),
                RandomForestClassifier(max_depth=5, n_estimators=10, max_features=1),
                MLPClassifier(alpha=1, max_iter=1000),
                AdaBoostClassifier(),
                GaussianNB(),
                QuadraticDiscriminantAnalysis()]


            #print np.mean(msl.cross_validate(lda,var,y,cv=6)['test_score'])
            scores_classif_all_classifiers = [np.mean(msl.cross_validate(classifiers[iii],var,y,cv=6)['test_score']) for iii in range(0,len(classifiers))]
            accuracy_scores.append([names,scores_classif_all_classifiers])
    #        y_pred_LDA_postLDA = msl.cross_val_predict(lda,var,y,cv=6)

    return accuracy_scores,lims,len(y[y==0])/6,len(y[y==0])
