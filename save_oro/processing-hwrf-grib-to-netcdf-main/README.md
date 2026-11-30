# Processing HWRF GRIB to NETCDF

(ENGLISH)

## Introduction and dataset description

These scripts allow to convert a list of [HWRF forecast files](https://www.nco.ncep.noaa.gov/pmb/products/hur/) from GRIB2 to NETCDF format. 
The procedure generates several levels of outputs, starting from the simple metadata file to the centered and polar-projected netCDF file. There are four main steps leading to these outputs :
- [ ] The GRIB file referencing (python function gen_metadata()) consists in producing a netCDF file containing all basic information (date, forecast time, location, TC event, basin, track direction and intensification rate) gathered from the HWRF "core" and "storm" GRIB2 files as well as the "trak" generated for each forecast. The output files are stored in the GRIB_METADATA/ directory.
- [ ] The raw conversion to netCDF (python function grib2netcdf()) : the output is a netCDF file containing metadata from the previous step + chosen variables (editable) at a specified level (editable, surface by default). The output files are stored in the grib SURFACE_NETCDF_RAW/ directory.
- [ ] The center position retrieval (python function cmp_cnt()). The procedure retrieves the precise center position using a specific algorithm, and adds this position to the netCDF output file. The outputs are stored in SURFACE_CARTESIAN_CNT/
- [ ] The polar projection. The previous files are projected from the lon/lat grid to a polar r/theta grid with 500 km radial extent and 1 degree azimuthal resolution. Outputs are stored in SURFACE_POLAR_CNT

The functions can be called from the editable script do_hwrf_proc.py. The user can chose the variables to extract from HWRF GRIB files, the vertical level at which to extract them, and the output paths (see further explanations in the file do_hwrf_proc.py)

## User Procedure ##

To perform the GRIB files processing, the 4 following steps are required :

- [ ] Edit the main script do_hwrf_proc.py to fill in the output path (i.e. $path_gen, currently /home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/) and optional processing options (vertical level and number of steps)

- [ ] Edit the listing generator script gen_grib_listing.py in order to fill in the path of input GRIB files and to chose the desired forecast hours (default : 0, 3 and 6 h) and file types (default : core and storm). See the python file for more details and detailed instructions.

- [ ] Generate the listing of GRIB files : 

```
/home1/datahome/lvinour/conda-env/hwrf/bin/python gen_grib_listing.py
```
The listing is stored to $path_gen/listings/list_core_grib_files.txt

- [ ] Launch the parallel run on DATARMOR using the following command (listing path to modify if necessary) :
```
prun --split-max-jobs=1000 --background -e do_hwrf_proc.pbs /home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/listings/list_core_grib_files.txt

```

## Data Access ##

The data are available at the following path on DATARMOR : /home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/. They are stored depending on their type (cf. introduction), and according to their date (by directory : yyyy/mm/dd/)



(FRENCH)

## Introduction  et description du dataset

Ces scripts permettent de convertir une liste fichiers HWRF au format GRIB2 en fichiers NETCDF. 
La procédure permet de générer plusieurs niveaux de fichiers, allant de la simple métadonnée au fichier NETCDF projeté en polaire par rapport au centre du cyclone. Elle est constituée de 4 étapes : 
1. Référencer les fichiers GRIB par rapport au fichier de track correspondant et en extraire les métadonnées (date, infos relatives au forecast, position, basin, direction du track et taux d'intensification du cyclone) au format netCDF.
2. Convertir les fichiers source du format GRIB2 au format netCDF, en sélectionnant un niveau vertical et une liste de variables choisies au préalable
3. Calculer et enregistrer la position du centre du cyclone.
4. Convertir les fichiers d'une grille cartésienne lon/lat à une grille polaire r/theta

A chacune de ces étapes est associé un type de fichier de sortie et un script:

- [ ] Pour le référencement, le script gen_metadata stocke les fichiers de métadonnées en vrac dans le dossier GRIB_METADATA/
- [ ] Pour la conversion netCDF, le script grib2netcdf stocke les fichiers convertis dans le dossier SURFACE_NETCDF_RAW/
- [ ] Pour l'extraction du centre, le script cmp_cnt stocke les fichiers centrés dans le dossier SURFACE_CARTESIAN_CNT/
- [ ] Pour la conversion en polaire, le script pro2polar stocke les fichiers en polaire dans le dossier SURFACE_POLAR_CNT/

Les différents scripts peuvent être appelés depuis le script éditable do_hwrf_proc.py, qui permet aussi de choisir le nombre d'étapes de traitement, le chemin où stocker les sorties et le niveau vertical auquel extraire les variables des fichiers GRIB (explications détaillées dans le fichier do_hwrf_proc.py).

## Procédure utilisateur

Pour exécuter le traitement des fichiers GRIB, 4 étapes sont nécessaires :

- [ ] Editer le script principal pour renseigner le chemin de stockage des fichiers et les éventuelles options de traitement (niveau vertical et nombre d'étapes)

- [ ] Editer le fichier de listing des fichiers grib gen_grib_listing.py afin de renseigner le chemin des fichiers GRIB et de choisir les types de fichiers et les heures de forecast désirées. \
Par défaut, on sélectionne les .core et .storm en enlevant nles doublons .core, et les heures de forecast 0,3 et 6. Lire le fichier gen_grib_listing.py pour plus de détails sur l'édition. 

- [ ] Générer le listing des fichiers GRIB : 

```
/home1/datahome/lvinour/conda-env/hwrf/bin/python gen_grib_listing.py
```
Le fichier de listing est ainsi généré au chemin choisi à l'étape précédente.

- [ ] Lancer la procédure en parallèle sur datarmor à l'aide la commande suivante (path du listing à modifier si nécessaire): 
```
prun --split-max-jobs=1000 --background -e do_hwrf_proc.pbs /home/datawork-lops-siam-moawi/PROJECTS/CTROVAGUES/TC_1KM_WRF_MN/outputs/HWRF/listings/list_core_grib_files.txt

```

## Description de la procédure
