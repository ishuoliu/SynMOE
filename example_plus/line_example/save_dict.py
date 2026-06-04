import pickle


label_dict = {
    'annotation_argument_list': 0,
    'field_access': 1,
    'formal_parameter': 2,
    'array_access': 3,
    'parenthesized_expression': 4,
    'scoped_identifier': 5,
    'package_declaration': 6,
    'for_statement': 7,
    'return_statement': 8,
    'catch_formal_parameter': 9,
    'resource': 10,
    'receiver_parameter': 11,
    'dimensions_expr': 12,
    'update_expression': 13,
    'import_declaration': 14,
    'enum_constant': 15,
    'cast_expression': 16,
    'method_declaration': 17,
    'interface_declaration': 18,
    'enhanced_for_statement': 19,
    'special': 20,
    'compact_constructor_declaration': 21,
    'element_value_array_initializer': 22,
    'argument_list': 23,
    'enum_declaration': 24,
    'method_reference': 25,
    'object_creation_expression': 26,
    'element_value_pair': 27,
    'throw_statement': 28,
    'marker_annotation': 29,
    'expression_statement': 30,
    'unary_expression': 31,
    'identifier': 32,
    'annotation': 33,
    'array_initializer': 34,
    'class_declaration': 35,
    'method_invocation': 36,
    'constructor_declaration': 37,
    'switch_label': 38,
    'assignment_expression': 39,
    'assert_statement': 40,
    'labeled_statement': 41,
    'instanceof_expression': 42,
    'inferred_parameters': 43,
    'continue_statement': 44,
    'ternary_expression': 45,
    'break_statement': 46,
    'binary_expression': 47,
    'explicit_constructor_invocation': 48,
    'variable_declarator': 49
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
