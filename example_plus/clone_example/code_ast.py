import sys
import pickle
import statistics
import re
import json
from tqdm import tqdm
from tree_sitter import Language, Parser


class stack_list():
    def __init__(self, nums=[]):
        self._array = nums

    def is_Empty(self):
        if not self._array:
            return True
        else:
            return False

    def length(self):
        return len(self._array)

    def top(self):
        return self._array[-1]

    def push(self, num):
        self._array.append(num)

    def pop(self):
        return self._array.pop()

    def travel(self):
        print(self._array)


def make_move_parse(cursor, move, steps):
    """
        The tree is recursively traversed. Information about each node is saved, including
        the type of node, the start and end point of nodes within the involved scope.
    :param cursor:
        Denotes the current location of cursor, namely the location of the node.
        Current node can be retrieved by cursor.node.
    :param move:
        Denotes the current moving direction.
    :param steps:
        Uses a list to save the node information.
        What is saved is the result of preorder traversal, namely root -> left -> right.
    """

    if (move == "down"):
        steps.append("down")

        if cursor.node.type == "comment":
            steps.append("A comment.")
        else:
            steps.append(cursor.node)
        if (cursor.goto_first_child()):
            make_move_parse(cursor, "down", steps)
        elif (cursor.goto_next_sibling()):
            make_move_parse(cursor, "right", steps)
        elif (cursor.goto_parent()):
            make_move_parse(cursor, "up", steps)

    elif (move == "right"):
        steps.append("right")

        if cursor.node.type == "comment":
            steps.append("A comment.")
        else:
            steps.append(cursor.node)
        if (cursor.goto_first_child()):
            make_move_parse(cursor, "down", steps)

        elif (cursor.goto_next_sibling()):
            make_move_parse(cursor, "right", steps)

        elif (cursor.goto_parent()):
            make_move_parse(cursor, "up", steps)

    elif move == "up":
        steps.append("up")

        if cursor.node.type == "comment":
            steps.append("A comment.")
        if (cursor.goto_next_sibling()):
            make_move_parse(cursor, "right", steps)

        elif (cursor.goto_parent()):
            make_move_parse(cursor, "up", steps)


def extract_span(start, end, code_list: list):
    if int(start[0]) == int(end[0]):
        return code_list[start[0]][start[1]: end[1]]
    else:
        span = code_list[start[0]][start[1]:]
        for i in range(start[0] + 1, end[0]):
            span += code_list[i]
        span += code_list[end[0]][: end[1]]
        return span


def parse_ast(tree, code_str, split_tokens=False):
    sys.setrecursionlimit(100000)

    cursor = tree.walk()
    steps_record = []      ## all parsing steps
    parsed_node_type = []      ## nodes content parsed based on the steps_record
    parsed_node_span = []

    make_move_parse(cursor, "down", steps_record)
    code_list = code_str.split("\n")

    # print("------------------ steps record ------------------")
    # print(steps_record)
    # print("--------------------------------------------------")

    self_type = stack_list()
    # self_type.push("identifier")

    for i, node in enumerate(steps_record):
        if node == "down" and i != 0:
            if steps_record[i - 1].type != "ERROR":
                self_type.push(steps_record[i - 1].type)
            else:
                self_type.push("identifier")

        if node == "up":
            self_type.pop()

        if not isinstance(node, str):
            # if node.type in ["ERROR", "string_start", "string_content", "string_end"]:
            if node.type in ["ERROR"]:
                continue

            if steps_record[i + 1] in ["right", "up"]:
                s = node.start_point
                e = node.end_point
                node_span = extract_span(s, e, code_list)


                parsed_node_span.append(node_span)

                if node.type == "identifier":
                    parsed_node_type.append(self_type.top())
                else:
                    parsed_node_type.append("special")
                # parsed_node_span.append(node_span)
                # parsed_node_type.append("special")
                # parsed_node_type.append(node.type)

    assert len(parsed_node_type) == len(parsed_node_span)
    return parsed_node_type, parsed_node_span


def align_tokens(args, code_tokens, node_type, node_span):
    # Implement left-to-right pointer-based alignment between tokenizer tokens and AST leaf nodes.
    with open("myDictionary.pkl", "rb") as tf:
        new_dict = pickle.load(tf)

    cur_len = len(new_dict)
    # ensure special keys exist
    if 'tokenizer' not in new_dict:
        new_dict['tokenizer'] = cur_len
        cur_len += 1
    if 'padding' not in new_dict:
        new_dict['padding'] = cur_len
        cur_len += 1
    if 'without' not in new_dict:
        new_dict['without'] = cur_len
        cur_len += 1
    if 'comment' not in new_dict:
        new_dict['comment'] = cur_len
        cur_len += 1

    # normalize leaf node strings (remove whitespace)
    leaf_texts = ["".join(s.split()) for s in node_span]

    # helper to normalize tokenizer artifacts (e.g., leading space markers)
    def _norm(tok: str):
        return tok.replace('Ġ', '').replace('▁', '')

    Nt = len(code_tokens)
    Nleaf = len(leaf_texts)

    code_label = [new_dict['without']] * Nt

    i = 0  # token pointer
    j = 0  # leaf pointer

    while i < Nt:
        tok = code_tokens[i]
        tnorm = _norm(tok)

        # Detect special tokens: heuristic — tokens wrapped in angle brackets
        if tok.startswith('<') and tok.endswith('>'):
            code_label[i] = new_dict['tokenizer']
            i += 1
            continue

        # Skip empty normalized tokens
        if tnorm == "":
            code_label[i] = new_dict['without']
            i += 1
            continue

        # If no more leaves, mark remaining tokens as without
        if j >= Nleaf:
            code_label[i] = new_dict['without']
            i += 1
            continue

        leaf = leaf_texts[j]

        # If current leaf looks like a comment, label token(s) as comment
        if ('//' in leaf) or ('/*' in leaf) or ('#' in leaf) or leaf.startswith('/*') or leaf.startswith('//'):
            # accumulate tokens until the concatenation equals the comment leaf (or give up)
            mid = _norm(tok)
            indices = [i]
            k = i + 1
            while k < Nt and len(mid) < len(leaf):
                mid += _norm(code_tokens[k])
                indices.append(k)
                k += 1
            if mid == leaf:
                for idx in indices:
                    code_label[idx] = new_dict['comment']
                i = k
                j += 1
            else:
                code_label[i] = new_dict['comment']
                i += 1
            continue

        # Try exact match of current token to current leaf
        if tnorm == leaf:
            lab = new_dict.get(node_type[j], new_dict['without'])
            code_label[i] = lab
            i += 1
            j += 1
            continue

        # Otherwise token is likely a subtoken of the leaf: accumulate until match or fail
        mid = tnorm
        indices = [i]
        k = i + 1
        while k < Nt and len(mid) < len(leaf):
            mid += _norm(code_tokens[k])
            indices.append(k)
            k += 1

        if mid == leaf:
            lab = new_dict.get(node_type[j], new_dict['without'])
            for idx in indices:
                code_label[idx] = lab
            i = k
            j += 1
            continue
        else:
            # fallback: cannot align — mark current token as without and advance
            code_label[i] = new_dict['without']
            i += 1

    # pad to block size
    padding_length = max(0, args.block_size - len(code_label))
    code_label += [new_dict['padding']] * padding_length

    return code_label, len(new_dict)


def is_sequence(s: str, t: str):
    n, m = len(s), len(t)
    i = j = 0
    while i < n and j < m:
        if s[i] == t[j]:
            i += 1
        j += 1
    return i == n


def code_parser(example, lang):
    Language.build_library(
        '../build/my-languages.so',
        [
            '../vendor/tree-sitter-cpp',
            '../vendor/tree-sitter-java',
            '../vendor/tree-sitter-python'
        ]
    )

    if lang == "python":
        LANGUAGE = Language('../build/my-languages.so', 'python')
    elif lang == "java":
        LANGUAGE = Language('../build/my-languages.so', 'java')
    elif lang == "cpp":
        LANGUAGE = Language('../build/my-languages.so', 'cpp')
    else:
        assert False, "Invalid Language!"


    parser = Parser()
    parser.set_language(LANGUAGE)
    tree = parser.parse(bytes(example, "utf-8"))

    node_type, node_span = parse_ast(tree, example, False)

    return node_type, node_span



# if __name__ == "__main__":
#     train_file_path = "../../dataset/POJ-104/train.jsonl"
#     eval_file_path = "../../dataset/POJ-104/valid.jsonl"
#     test_file_path = "../../dataset/POJ-104/test.jsonl"
#
#     all_type = set()
#
#
#     data = []
#     with open(train_file_path) as f:
#         for line in f:
#             line = line.strip()
#             js = json.loads(line)
#             data.append(js)
#
#     with open(eval_file_path) as f:
#         for line in f:
#             line = line.strip()
#             js = json.loads(line)
#             data.append(js)
#
#     with open(test_file_path) as f:
#         for line in f:
#             line = line.strip()
#             js = json.loads(line)
#             data.append(js)
#
#     for idx, js in tqdm(enumerate(data), total=len(data)):
#         example = js['code']
#         node_type, node_span = code_parser(example, lang="cpp")
#         all_type = set.union(all_type, set(node_type))
#
#     print(all_type)
#     print(len(all_type))
















