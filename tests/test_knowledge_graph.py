def test_calculate_edge_weight_combines_similarity_and_shared_concepts(simple_graph):
    weight = simple_graph._calculate_edge_weight(
        node1=0, node2=1, similarity_score=0.9, shared_concepts={"greenhouse gas"},
        alpha=0.7, beta=0.3,
    )
    # node0 has 2 concepts, node1 has 2 concepts -> max_possible_shared = 2
    # normalized_shared = 1/2 = 0.5
    expected = 0.7 * 0.9 + 0.3 * 0.5
    assert abs(weight - expected) < 1e-9


def test_calculate_edge_weight_handles_zero_concepts_without_division_error(simple_graph):
    simple_graph.graph.add_node(4, content="empty", concepts=[])
    simple_graph.graph.add_node(5, content="empty2", concepts=[])
    weight = simple_graph._calculate_edge_weight(4, 5, similarity_score=0.85, shared_concepts=set())
    assert weight == 0.7 * 0.85  # normalized_shared_concepts term is 0, no ZeroDivisionError


def test_lemmatize_concept_normalizes_case_and_form(simple_graph):
    result = simple_graph.lemmatize_concept("Greenhouse Gases")
    assert result == "greenhouse gas"


def test_graph_has_expected_structure(simple_graph):
    assert simple_graph.graph.number_of_nodes() == 4
    assert simple_graph.graph.has_edge(0, 1)
    assert simple_graph.graph[0][1]["weight"] == 0.9
