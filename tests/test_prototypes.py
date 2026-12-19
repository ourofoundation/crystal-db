"""Prototypes: anonymous cells, matching, and the two datasets."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from crystaldb.prototypes import (
    DISORDERED,
    KNOWN,
    MEMBERS,
    NEW,
    ORDERING_OF_KNOWN,
    PROTOTYPES,
    TOO_LARGE,
    Prototypes,
    Unsupported,
    anonymous_formula,
    canonical,
    cluster,
    entry,
    isomorphic,
    pack,
    prepare,
    unpack,
)
from crystaldb.testing import FakeOuro


def rock_salt(a, b, edge):
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(edge), [a, b], [[0, 0, 0], [0.5, 0.5, 0.5]])


def cesium_chloride(a, b, edge):
    return Structure(Lattice.cubic(edge), [a, b], [[0, 0, 0], [0.5, 0.5, 0.5]])


def rutile(a, b, edge=4.6, c=2.96, u=0.305):
    return Structure.from_spacegroup(
        "P4_2/mnm", Lattice.tetragonal(edge, c), [a, b], [[0, 0, 0], [u, u, 0]]
    )


def bcc(element, edge):
    return Structure(Lattice.cubic(edge), [element, element], [[0, 0, 0], [0.5, 0.5, 0.5]])


@pytest.fixture
def prototypes(tmp_path):
    fake = FakeOuro(tmp_path / "server.db")
    fake.add_prototypes()
    return Prototypes(fake.store())


def test_canonical_forgets_elements_scale_and_cell_choice():
    nacl = canonical(rock_salt("Na", "Cl", 5.64))
    mgo = canonical(rock_salt("Mg", "O", 4.21).make_supercell([2, 1, 1], in_place=False))
    assert nacl.key == mgo.key == ("1:1", 2)
    assert nacl.space_group == 225
    assert nacl.structure.volume == pytest.approx(2.0)
    assert isomorphic(nacl.structure, mgo.structure)
    assert not isomorphic(nacl.structure, canonical(cesium_chloride("Cs", "Cl", 4.12)).structure)


def test_species_are_labeled_by_site_count():
    tio2 = canonical(rutile("Ti", "O"))
    assert tio2.key == ("1:2", 6)
    assert anonymous_formula(tio2.role_counts) == "AB2"
    # Which element is the minority does not matter.
    assert isomorphic(tio2.structure, canonical(rutile("F", "Mg")).structure)


def test_packed_cells_still_match():
    cell = canonical(rutile("Ti", "O")).structure
    assert isomorphic(unpack(pack(cell)), cell)


def test_structures_without_a_prototype():
    disordered = Structure(Lattice.cubic(3.0), [{"Cu": 0.5, "Au": 0.5}], [[0, 0, 0]])
    with pytest.raises(Unsupported) as error:
        prepare(disordered)
    assert error.value.reason == DISORDERED
    coords = np.random.default_rng(0).random((40, 3))
    large = Structure(Lattice.cubic(12.0), ["Si"] * 40, coords)
    with pytest.raises(Unsupported) as error:
        prepare(large)
    assert error.value.reason == TOO_LARGE


def test_assign_creates_a_prototype_once(prototypes):
    first = prototypes.assign(rock_salt("Na", "Cl", 5.64), structure_id="s1", source="alexandria", source_id="agm1")
    assert first.created and first.prototype.label == "AB_cF8_225"
    assert first.prototype.published and not first.prototype.experimental
    assert first.prototype.exemplar_formula == "NaCl"

    second = prototypes.assign(rock_salt("Mg", "O", 4.21), structure_id="s2", source="mp", experimental=True)
    assert not second.created and second.prototype.id == first.prototype.id
    assert prototypes.members(first.prototype.id) == 2
    # An experimental member makes the prototype experimental.
    assert prototypes.of("s2").experimental

    other = prototypes.assign(cesium_chloride("Cs", "Cl", 4.12), structure_id="s3", source="mp")
    assert other.created and other.prototype.id != first.prototype.id


def test_structures_without_a_prototype_are_recorded(prototypes):
    disordered = Structure(Lattice.cubic(3.0), [{"Cu": 0.5, "Au": 0.5}], [[0, 0, 0]])
    assert prototypes.assign(disordered, structure_id="s1", source="ouro").reason == DISORDERED
    rows = prototypes.store.query(f"SELECT * FROM {prototypes.store.table(MEMBERS)}")
    assert [(row["id"], row["prototype_id"], row["reason"]) for row in rows] == [("s1", None, DISORDERED)]


def test_check_known_and_new(prototypes):
    assert prototypes.check(rock_salt("Na", "Cl", 5.64)).status == NEW
    prototypes.assign(rock_salt("Na", "Cl", 5.64), structure_id="s1", source="mp", source_id="mp-22862")
    result = prototypes.check(rock_salt("Li", "F", 4.03))
    assert result.status == KNOWN and result.match.exemplar_source_id == "mp-22862"
    assert prototypes.check(rutile("Ti", "O")).status == NEW


def test_a_generated_prototype_is_not_prior_art(prototypes):
    made = prototypes.assign(rutile("Ti", "O"), structure_id="s1", source="ggen")
    assert made.created and not made.prototype.published
    result = prototypes.check(rutile("Sn", "O", 4.74, 3.19))
    assert result.status == NEW and result.match is None
    assert result.ouro_match.id == made.prototype.id
    # The same prototype from a published source makes it prior art.
    prototypes.assign(rutile("Sn", "O", 4.74, 3.19), structure_id="s2", source="mp")
    assert prototypes.check(rutile("Ti", "O")).status == KNOWN


def test_an_ordering_of_a_known_prototype(prototypes):
    prototypes.assign(bcc("Fe", 2.87), structure_id="s1", source="mp")
    # CsCl is bcc with its two sites told apart.
    result = prototypes.check(cesium_chloride("Fe", "Al", 2.9))
    assert result.status == ORDERING_OF_KNOWN and result.match.anonymous_formula == "A"


def test_cluster_groups_a_key_and_prefers_experimental_exemplars():
    entries = [
        entry(rock_salt("Na", "Cl", 5.64), structure_id="a", source="ggen", formula="NaCl"),
        entry(rock_salt("Mg", "O", 4.21), structure_id="b", source="alexandria", source_id="agm2", formula="MgO"),
        entry(rock_salt("Li", "F", 4.03), structure_id="c", source="mp", source_id="mp-1", formula="LiF", experimental=True),
        entry(cesium_chloride("Cs", "Cl", 4.12), structure_id="d", source="ggen", formula="CsCl"),
    ]
    assert {item.key for item in entries} == {("1:1", 2)}
    found, members = cluster(entries)
    by_exemplar = {prototype.exemplar_formula: prototype for prototype in found}
    assert set(by_exemplar) == {"LiF", "CsCl"}
    assert by_exemplar["LiF"].published and by_exemplar["LiF"].experimental
    assert not by_exemplar["CsCl"].published
    assert {row["id"]: row["prototype_id"] for row in members} == {
        "a": by_exemplar["LiF"].id,
        "b": by_exemplar["LiF"].id,
        "c": by_exemplar["LiF"].id,
        "d": by_exemplar["CsCl"].id,
    }


def test_cluster_joins_existing_prototypes(prototypes):
    made = prototypes.assign(rock_salt("Na", "Cl", 5.64), structure_id="s1", source="ggen").prototype
    existing = prototypes.read([("1:1", 2)])
    found, members = cluster(
        [entry(rock_salt("Mg", "O", 4.21), structure_id="b", source="mp", formula="MgO")], existing
    )
    # Nothing new, but the prototype is now published.
    assert [(prototype.id, prototype.published) for prototype in found] == [(made.id, True)]
    assert members[0]["prototype_id"] == made.id
    assert prototypes.store.query(f"SELECT COUNT(*) AS n FROM {prototypes.store.table(PROTOTYPES)}")[0]["n"] == 1


def test_reads_are_paged(prototypes, monkeypatch):
    import crystaldb.prototypes as module

    monkeypatch.setattr(module, "READ_ROWS", 1)
    prototypes.assign(rock_salt("Na", "Cl", 5.64), structure_id="s1", source="mp")
    prototypes.assign(cesium_chloride("Cs", "Cl", 4.12), structure_id="s2", source="mp")
    assert len(prototypes.read([("1:1", 2)])) == 2
    assert prototypes.check(cesium_chloride("Fe", "Al", 2.9)).status == KNOWN
