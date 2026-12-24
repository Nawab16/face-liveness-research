until grep -q "^DONE" logs/cs_score_clip.log || grep -q Traceback logs/cs_score_clip.log; do sleep 20; done
python cs_score.py other > logs/cs_score_other.log 2>&1
PYTHONIOENCODING=utf8 python cs_analyze.py > logs/cs_analyze.log 2>&1
echo FINISHED >> logs/cs_analyze.log
