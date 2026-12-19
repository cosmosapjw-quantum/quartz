from c03_openings import identity,check_splits
import pytest
def test_overlap():
    with pytest.raises(ValueError):
        check_splits({'exploration':[('tictactoe',[0])],'confirmation':[('tictactoe',[0])]})
def test_role():
    with pytest.raises(ValueError):check_splits({'other':[('tictactoe',[1])]})
def test_groups():
    assert check_splits({'training':[('chess',['a2a3'])],'exploration':[('othello6',[0])],'confirmation':[('tictactoe',[0]),('tictactoe',[0])]})==3
    assert identity('go9_cn',[3,4])!=identity('go9_cn',[4,3])
def test_alias():
    with pytest.raises(ValueError):identity('chess',[1])
    with pytest.raises(ValueError):identity('tictactoe',[True])
