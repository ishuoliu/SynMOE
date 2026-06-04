import pickle


label_dict = {
    'list_splat': 0,
    'default_parameter': 1,
    'if_clause': 2,
    'subscript': 3,
    'generic_type': 4,
    'call': 5,
    'dictionary_splat': 6,
    'for_in_clause': 7,
    'expression_statement': 8,
    'list': 9,
    'except_clause': 10,
    'exec_statement': 11,
    'class_definition': 12,
    'list_splat_pattern': 13,
    'boolean_operator': 14,
    'tuple': 15,
    'lambda_parameters': 16,
    'argument_list': 17,
    'function_definition': 18,
    'list_pattern': 19,
    'comparison_operator': 20,
    'keyword_argument': 21,
    'parenthesized_expression': 22,
    'chevron': 23,
    'elif_clause': 24,
    'expression_list': 25,
    'format_expression': 26,
    'print_statement': 27,
    'as_pattern': 28,
    'set': 29,
    'generator_expression': 30,
    'return_statement': 31,
    'assignment': 32,
    'if_statement': 33,
    'as_pattern_target': 34,
    'special': 35,
    'binary_operator': 36,
    'aliased_import': 37,
    'attribute': 38,
    'dotted_name': 39,
    'raise_statement': 40,
    'yield': 41,
    'delete_statement': 42,
    'lambda': 43,
    'set_comprehension': 44,
    'with_item': 45,
    'dictionary_splat_pattern': 46,
    'nonlocal_statement': 47,
    'await': 48,
    'typed_parameter': 49,
    'pattern_list': 50,
    'slice': 51,
    'for_statement': 52,
    'type': 53,
    'pair': 54,
    'assert_statement': 55,
    'augmented_assignment': 56,
    'unary_operator': 57,
    'not_operator': 58,
    'global_statement': 59,
    'tuple_pattern': 60,
    'list_comprehension': 61,
    'interpolation': 62,
    'while_statement': 63,
    'parameters': 64,
    'typed_default_parameter': 65,
    'conditional_expression': 66
}


if __name__ == "__main__":
    # 保存文件
    with open("myDictionary.pkl", "wb") as tf:
        pickle.dump(label_dict, tf)

    # 读取文件
    # with open("myDictionary.pkl", "rb") as tf:
    #     new_dict = pickle.load(tf)
    #
    # print(new_dict.items())
