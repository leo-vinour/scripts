#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Tue Jun  4 13:18:20 2019

@author: lvinour
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
import scipy as scp
import sklearn.svm as svm
import sklearn.model_selection as msl
import sklearn.discriminant_analysis as dan
import sklearn.neighbors as nbr
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
import scipy as sp
import matplotlib as mpl

def remove_nan_samples(varlist):
    
    """ keep only samples where none variable is NaN """
    nan_ind = np.zeros(len(varlist[0]))
    for var in varlist:
        nan_ind[np.isnan(var)]=1
    varlist_out = [np.array(var)[nan_ind==0] for var in varlist]
    return nan_ind,varlist_out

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

def make_classif(varlist,var_labels,var_labels_plots,imgIDs,outpath,inds_vars_classif,inds_vars_classifiers,file_out=None,deal_outl=False, \
                 classif_groups='amplitude',model_names=['Linear','LinearSVC','Poly','Gaussian'],n_classes=3, \
                 fracs=[0.,0.33,0.66,1.],rmv_center_classes=False,cmap_classes='coolwarm'):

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
    


    nan_ind,varlist_nonan = remove_nan_samples(varlist)
    imgIDs_nonan = imgIDs[nan_ind==0]

    if deal_outl != False:
        varlist_nonan = np.delete(varlist_nonan,deal_outl,1)
        imgIDs_nonan = np.delete(imgIDs_nonan,deal_outl,0)

    for ii in range(0,len(inds_vars_classif)):

        classes_asym = varlist_nonan[inds_vars_classif[ii]]*0.

        if classif_groups == 'amplitude':
            for iii in range(0,n_classes):
                inds = np.where((varlist_nonan[inds_vars_classif[ii]] > np.quantile(varlist_nonan[inds_vars_classif[ii]],fracs[iii])) & \
                            (varlist_nonan[inds_vars_classif[ii]] < np.quantile(varlist_nonan[inds_vars_classif[ii]],fracs[iii+1])))[0]
                classes_asym[inds] = iii
            type_classif = 'amplitude-'+'-'.join([str(f) for f in fracs[1:-1]])+'-'+str(n_classes)+'cl'

        else:
            for iii in range(0,n_classes):
                inds = [np.where(imgIDs_nonan == k)[0] for k in classif_groups[iii] if len(np.where(imgIDs_nonan == k)[0])!=0]
                inds = np.array([k[0] for k in inds])
                classes_asym[inds] = iii
            type_classif = 'chosen-groups-'+str(n_classes)+'cl'

        varlist_nonan_classif = np.array(varlist_nonan)[np.array(inds_vars_classifiers[ii])]

        if rmv_center_classes == True:
            type_classif += '-no-mid-classes'
            inds_med = np.where((classes_asym != 0) & (classes_asym != n_classes-1))
            varlist_nonan_classif = np.delete(varlist_nonan_classif,inds_med,1)
            classes_asym = np.delete(classes_asym,inds_med,0)

        var_labels_classif = np.array(var_labels)[np.array(inds_vars_classifiers[ii])]
        var_labels_plots_classif = np.array(var_labels_plots)[np.array(inds_vars_classifiers[ii])]

        if file_out == None:
            outpath_plots = outpath+'plots/'+'Classification/'+'-'.join(var_labels_classif)+'_vs_'+var_labels[inds_vars_classif[ii]]+'_'+type_classif+'/'
        else:
            outpath_plots = outpath+'plots/'+'Classification/'+file_out+'_vs_'+var_labels[inds_vars_classif[ii]]+'_'+type_classif+'/'
        if not os.path.isdir(outpath_plots):
            os.system('mkdir -p '+outpath_plots)

        # Load data
        X, y = varlist_nonan_classif.transpose(),classes_asym
        print(X.shape)
        print(y.shape)

        # Standardize data
        sc = MinMaxScaler()
        X = sc.fit_transform(X) # Scale data between 0 and 1
        sc = StandardScaler()
        X = sc.fit_transform(X) # Scale data between 0 and 1


        maximizer = dan.LinearDiscriminantAnalysis(solver='eigen',n_components=2)
        maximizer.fit(X,y)
        X_sep = maximizer.transform(X)

        # #############################################################################
        # Plot functions
        def plot_data(lda, X, y, y_pred, rmv_center_classes, fig_index):

            splot = plt.subplot(2, 2, fig_index)
            if fig_index == 1:
                plt.title('Linear Discriminant Analysis')
                plt.ylabel('Data with\n fixed covariance')
            elif fig_index == 2:
                plt.title('Quadratic Discriminant Analysis')
            elif fig_index == 3:
                plt.ylabel('Data with\n varying covariances')

            tp = (y == y_pred)  # True Positive
            tps = [tp[y==ii] for ii in set(y)]
            Xs = [X[y==ii] for ii in set(y)]
            Xs_tp = [Xs[ii][tps[ii]] for ii in range(0,len(tps))]
            Xs_fp = [Xs[ii][~tps[ii]] for ii in range(0,len(tps))]                

            # class 0: dots
            plt.scatter(Xs_tp[0][:, 0], Xs_tp[0][:, 1], marker='.', color='red',label='Class 0')
            plt.scatter(Xs_fp[0][:, 0], Xs_fp[0][:, 1], marker='x',
                        s=20, color='darkred')  # dark red

            # class 1: dots
            plt.scatter(Xs_tp[1][:, 0], Xs_tp[1][:, 1], marker='.', color='blue',label='Class 1')
            plt.scatter(Xs_fp[1][:, 0], Xs_fp[1][:, 1], marker='x',
                        s=20, color='darkblue')  # dark blue

            # class 2: dots
            if not rmv_center_classes:
                plt.scatter(Xs_tp[2][:, 0], Xs_tp[2][:, 1], marker='.', color='green',label='Class 2')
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
            #Z = Z[:, 1].reshape(xx.shape)
            Z0 = Z0.reshape(xx.shape)
            Z1 = Z1.reshape(xx.shape)
            #Z2 = Z2.reshape(xx.shape)
            #plt.pcolormesh(xx, yy, Z0, cmap='red_blue_classes',
            #               norm=mpl.colors.Normalize(0., 1.), zorder=0)
            #plt.contour(xx, yy, Z0, [0.5], linewidths=2., colors='white')
            #plt.contour(xx, yy, Z1, [0.5], linewidths=2., colors='white')
            #plt.contour(xx, yy, Z2, [0.5], linewidths=2., colors='white')


            # means
            plt.plot(lda.means_[0][0], lda.means_[0][1],
                     '*', color='yellow', markersize=15, markeredgecolor='grey')
            plt.plot(lda.means_[1][0], lda.means_[1][1],
                     '*', color='yellow', markersize=15, markeredgecolor='grey')
            if not rmv_center_classes:
                plt.plot(lda.means_[2][0], lda.means_[2][1],
                         '*', color='yellow', markersize=15, markeredgecolor='grey')


            return splot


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

        cmap = mpl.colors.LinearSegmentedColormap(
            'red_blue_classes',
            {'red': [(0, 1, 1), (1, 0.7, 0.7)],
             'green': [(0, 0.7, 0.7), (1, 0.7, 0.7)],
             'blue': [(0, 0.7, 0.7), (1, 1, 1)]})
        plt.cm.register_cmap(cmap=cmap)

        fig = plt.figure(figsize=(10, 8), facecolor='white')
        plt.suptitle('Linear Discriminant Analysis vs Quadratic Discriminant Analysis',
                     y=0.98, fontsize=15)
        # Linear Discriminant Analysis
        if rmv_center_classes:
            var = np.c_[X[:,0],X_sep]
        else:
            var = X_sep
        
        lda = dan.LinearDiscriminantAnalysis(solver="svd", store_covariance=True)
        y_pred = lda.fit(var, y).predict(var)
        splot = plot_data(lda, var, y, y_pred, rmv_center_classes, fig_index=1)
        plot_lda_cov(lda, splot, rmv_center_classes)
        plt.axis('tight')
        plt.legend()
        # Quadratic Discriminant Analysis
        qda = dan.QuadraticDiscriminantAnalysis(store_covariance=True)
        y_pred = qda.fit(var, y).predict(var)
        splot = plot_data(qda, var, y, y_pred, rmv_center_classes, fig_index=2)
        plot_qda_cov(qda, splot, rmv_center_classes)
        plt.legend()
        plt.axis('tight')
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        
        plt.savefig(outpath_plots+'scatter_classes_'+var_labels[inds_vars_classif[ii]]+'_ellipses.png',dpi=200)
        plt.close(fig)










        """ Maximize Class Separation with Linear Discriminant Analysis """


        maximizer = dan.LinearDiscriminantAnalysis(solver='eigen',n_components=2)
        maximizer.fit(X,y)
        X_sep = maximizer.transform(X)


        colors_plt = ['firebrick','darkgreen','darkblue','darkviolet','darkorange']
        cmaps_plt = ['Reds','Greens','Blues','Purples','Oranges']

        fig,ax = plt.subplots(figsize=(5,5))
        for iii in range(0,len(set(y))):
            xplot = X[:,0][y==list(set(y))[iii]]
            yplot = X[:,1][y==list(set(y))[iii]]
            ax.scatter(xplot,yplot,c=colors_plt[iii])
            k = sp.stats.gaussian_kde([xplot,yplot])
            nbins=200
            lims_x = ax.get_xlim()
            lims_y = ax.get_ylim()
            xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
            zi = k(np.vstack([xi.flatten(), yi.flatten()]))
            zi = zi.reshape(xi.shape)
            ax.contour(xi, yi, zi, levels = np.linspace(np.min(zi),np.max(zi),20),cmap = cmaps_plt[iii],zorder=0)
        ax.set_title('Before LDA',fontsize=20)
        ax.set_xlabel(var_labels_classif[0],fontsize=16)
        ax.set_ylabel(var_labels_classif[1],fontsize=16)
        ax.tick_params(axis = 'both', which = 'major', labelsize = 16)
        plt.tight_layout()
        plt.savefig(outpath_plots+'LDA_separation_'+var_labels[inds_vars_classif[ii]]+'_before_LDA.png')
        plt.close(fig)
        
        if any(y==1):
            xx = np.squeeze(X_sep)[:,0]
            yy = np.squeeze(X_sep)[:,1]
            xlabel = 'Component 1'
            ylabel = 'Component 2'
        else:
            xx = X[:,0]
            yy = np.squeeze(X_sep)
            xlabel = var_labels_classif[0]
            ylabel = 'LDA Component'        
        fig,ax = plt.subplots(figsize=(5,5))
        for iii in range(0,len(set(y))):
            xplot = xx[y==list(set(y))[iii]]
            yplot = yy[y==list(set(y))[iii]]
            ax.scatter(xplot,yplot,c=colors_plt[iii],zorder=2)
            k = sp.stats.gaussian_kde([xplot,yplot])
            nbins=200
            lims_x = ax.get_xlim()
            lims_y = ax.get_ylim()
            xi, yi = np.mgrid[lims_x[0]:lims_x[1]:nbins*1j, lims_y[0]:lims_y[1]:nbins*1j]  #np.mgrid[x.min():x.max():nbins*1j, y.min():y.max():nbins*1j]
            zi = k(np.vstack([xi.flatten(), yi.flatten()]))
            zi = zi.reshape(xi.shape)
            ax.contour(xi, yi, zi, levels = np.linspace(np.min(zi),np.max(zi),20),cmap = cmaps_plt[iii],zorder=0)
        ax.set_xlabel(xlabel,fontsize=16)
        ax.set_ylabel(ylabel,fontsize=16)
        ax.set_title('After LDA',fontsize=20)
        ax.tick_params(axis = 'both', which = 'major', labelsize = 16)
        plt.tight_layout()
        plt.savefig(outpath_plots+'LDA_separation_'+var_labels[inds_vars_classif[ii]]+'_after_LDA.png',dpi=200)
        plt.close(fig)

        X_train, X_test, y_train, y_test = msl.train_test_split(X_sep, y, train_size=0.75, random_state=0, stratify=y)
        comp0 = 0
        comp1 = 1

        """ set up parameter ranges for parameter optimization """

        degree = sp.arange(0,4) # Degree of the polynomial kernel
        C = 10.0**sp.arange(-1,4) # Penality of the optimization problem
        gamma = 2.0**sp.arange(-4,4) # Scale of the RBF kernel

        best_params = []
        grids = []

        """ set up classification models for comparison """
        
        models = []
        params = []
        if 'Linear' in model_names:
            models.append(svm.SVC())
            params.append(dict(kernel=['linear'], C=C))
        if 'LinearSVC' in model_names:
            models.append(svm.LinearSVC())
            params.append(dict(C=C))
        if 'Poly' in model_names:
            models.append(svm.SVC())
            params.append(dict(kernel=['poly'],degree=degree, C=C))
        if 'Gaussian' in model_names:
            models.append(svm.SVC(dict(kernel=['rbf'],gamma=gamma, C=C)))
            params.append(dict(kernel=['rbf'],gamma=gamma, C=C))

        """ run parameter optimizer and store best values """

        for model,clf, params_ in zip(models,model_names, params):
            print("Classifier {}".format(clf))
            grid = msl.GridSearchCV(model,  # Set up the classifier
                            param_grid=params_, 
                            cv= 5,
                            n_jobs=-1) # Do the grid search in parallel
            grid.fit(X_train, y_train) # Run the grid search

            # Print some results
            print("Best score: {}".format(grid.best_score_)) # Default scorer in scikit is the correct classification rate
            print("Best set of hyperparameters: {}".format(grid.best_params_))

            # Learn the optimal model
            clf = grid.best_estimator_  # Get the best estimator
            clf.fit(X_train,y_train)  # Fit it using the training set

            # Predict new samples
            y_pred = clf.predict(X_test)
            best_params.append(grid.best_params_)
            grids.append(grid)
            # Compute the overall accuracies
            print("Correct classification rate on the test set: {}\n".format(accuracy_score(y_test,y_pred)))

        """ plot parameters optimization for models with several parameters """

        """ fit Models with data and best set of parameters """


        models = []

        if 'Linear' in model_names:
            i_mod = np.where(np.array(model_names)=='Linear')[0][0]
            models.append(svm.SVC(kernel=best_params[i_mod]["kernel"], C=best_params[i_mod]["C"]))
        if 'LinearSVC' in model_names:
            i_mod = np.where(np.array(model_names)=='LinearSVC')[0][0]
            models.append(svm.LinearSVC(C=best_params[i_mod]["C"]))
        if 'Poly' in model_names:
            i_mod = np.where(np.array(model_names)=='Poly')[0][0]
            models.append(svm.SVC(kernel='poly', degree=best_params[i_mod]["degree"], C=best_params[i_mod]["C"]))
        if 'Gaussian' in model_names:
            i_mod = np.where(np.array(model_names)=='Gaussian')[0][0]
            models.append(svm.SVC(kernel='rbf', gamma=best_params[i_mod]["gamma"], C=best_params[i_mod]["C"]))

        models = (clf.fit(X_train, y_train) for clf in models)

        """ Scatter Plots for model comparison """

        # title for the plots
        titles=[]
        if 'Linear' in model_names:
            titles.append('SVC with linear kernel')
        if 'LinearSVC' in model_names:
            titles.append('LinearSVC (linear kernel)')
        if 'Poly' in model_names:
            titles.append('SVC with polynomial kernel')
        if 'Gaussian' in model_names:
            titles.append('SVC with Gaussian kernel')

        fig, sub = plt.subplots(1,len(titles),figsize=(len(titles)*5,5))

        cm_bright = mpl.colors.ListedColormap(['#FF0000', '#0000FF'])
        if any(y==1):
            X0, X1 = X_sep[:,comp0], X_sep[:,comp1]
            T0, T1 = 'Component 1','Component 2'
        else:
            X0, X1 = np.arange(0,len(X_sep)), X_sep
            T0, T1 = 'Samples','LDA Component'

        for clf, title, ax in zip(models, titles, sub.flatten()):
            y_pred = clf.predict(X_test)
            if rmv_center_classes == True:
                yy = np.arange(X1.min(),X1.max(),0.02)
                Z = np.tile(clf.predict(yy.reshape(-1,1)),(len(X0),1))
                ax.contourf(X0,yy,Z.transpose(),cmap=cm_bright,alpha=0.8)
                ax.scatter(X0, X1, c=y, cmap=cm_bright, edgecolors='k')
                for pt in range(0,len(X0)):
                    ax.text(X0[pt],X1[pt],str(imgIDs_nonan[pt]),ha='left',va='bottom',size=4,rotation=45)
                ax.text(X0.min(),X1.min(),'Accuracy Scores:\n- General : '+'%.3f' %(accuracy_score(y_test,y_pred))+'\n'+'\n'.join(['- Class '+ \
                str(iii)+' : '+'%.3f' %(accuracy_score(y_test[y_test==iii],y_pred[y_test==iii])) for iii in [np.min(y_test),np.max(y_test)]]),ha='left',va='bottom', \
                        bbox=dict(boxstyle="round",ec='g',fc='w'))
                ax.set_xlim(X0.min(), X0.max())
                ax.set_ylim(X1.min(), X1.max())
                ax.set_xlabel(T0)
                ax.set_ylabel(T1)
                ax.set_title(title)
            else:
                xx, yy = make_meshgrid(X0, X1)
                plot_contours(ax, clf, xx, yy, cmap=cmap_classes)
                ax.scatter(X0, X1, c=y, cmap=cmap_classes, edgecolors='k',alpha=0.9)
                cmap = mpl.cm.get_cmap(name=cmap_classes)
                rgbas = cmap(np.linspace(0,1,n_classes))
                for iii in range(0,n_classes):
                    ax.scatter(X0[np.where(y==0)[0][0]],X1[np.where(y==0)[0][0]],c=rgbas[iii],edgecolors='k',label='class '+str(iii),alpha=0.9)
                for pt in range(0,len(X0)):
                    ax.text(X0[pt],X1[pt],str(imgIDs_nonan[pt]),ha='left',va='bottom',size=4,rotation=45)
                ax.annotate('Accuracy Scores:\n- General : '+'%.3f' %(accuracy_score(y_test,y_pred))+'\n'+'\n'.join(['- Class '+ \
                str(iii)+' : '+'%.3f' %(accuracy_score(y_test[y_test==iii],y_pred[y_test==iii])) for iii in range(0,n_classes)]),\
                (0.02,0.02),xycoords='axes fraction',ha='left',va='bottom',bbox=dict(boxstyle="round",alpha=0.8,ec='gray',fc='w'))
                ax.set_xlim(xx.min(), xx.max())
                ax.set_ylim(yy.min(), yy.max())
                ax.legend(loc=2)
                ax.set_title(title)

        plt.savefig(outpath_plots+'scatter_classes_'+var_labels[inds_vars_classif[ii]]+'.png',dpi=200)
        plt.close(fig)

        """ correlation circle """

        fig,ax = plt.subplots(figsize=(11,11))
        if any(y==1):
            minx,maxx = np.floor(min(np.min(maximizer.coef_[0]),np.min(maximizer.coef_[1]))),np.floor(max(np.max(maximizer.coef_[0]),np.max(maximizer.coef_[1]))+1)
            ax.set_xlim(minx,maxx) #même limites en abscisse
            ax.set_ylim(minx,maxx) #et en ordonnée
            plt.scatter(maximizer.coef_[0],maximizer.coef_[1],edgecolor='none', alpha=0.5,cmap='jet')
            for i in range(len(varlist_nonan_classif[:,0])):
                plt.text(maximizer.coef_[0,i],maximizer.coef_[1,i],var_labels_plots_classif[i],ha='left',va='bottom',size=4.,rotation=45)
            plt.xlabel('LDA Component 1',fontsize=24)
            plt.ylabel('LDA Component 2',fontsize=24)
            plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
            plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)
            circle = plt.Circle((0,0),1.,color='k',fill=False)
            ax.add_artist(circle)
        else:
            minx,maxx = np.floor(np.min(maximizer.coef_[0])),np.floor(np.max(maximizer.coef_[0]))+1
            ax.set_xlim(minx,maxx) #même limites en abscisse
            ax.set_ylim(-0.1,0.1) #et en ordonnée
            plt.scatter(maximizer.coef_[0],maximizer.coef_[0]*0,edgecolor='none', alpha=0.5,cmap='jet')
            for i in range(len(varlist_nonan_classif[:,0])):
                plt.text(maximizer.coef_[0,i],0,var_labels_classif[i],ha='left',va='bottom',size=4.,rotation=45)
            plt.xlabel('LDA Component')
            plt.plot([minx,maxx],[0,0],color='silver',linestyle='-',linewidth=1)
            plt.plot([0,0],[minx,maxx],color='silver',linestyle='-',linewidth=1)

        plt.savefig(outpath_plots+'correl_circle_lda_'+var_labels[inds_vars_classif[ii]]+'.png',dpi=200)
        plt.close(fig)
        
        print('Classification complete, graphs saved to '+outpath_plots)