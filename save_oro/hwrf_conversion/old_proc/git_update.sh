/bin/!bash

#######################################
#
#
#
#
#######################################

cp ../../do_hwrf_proc.pbs .
cp ../../do_hwrf_proc.py .
cp ../../fcts_grib_proc.py .
cp ../../fcts_hwrf_proc.py .
cp ../../gen_grib_listing.py .

git status
git add *.sh
git add *.py
git add *.pbs
git commit -m "ajout fichier"
git push
git status

