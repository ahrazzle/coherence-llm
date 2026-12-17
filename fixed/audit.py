"""Verify archived rotations and mixtures for the fresh held-out panel."""
from score_fixed import EVIDENCE, games
from audit_operations import audit


if __name__=="__main__":
    audit(EVIDENCE,games())
