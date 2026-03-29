#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "../../cpp_engine/include/vectordb.h"

#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
struct PyVectorDB
{
    PyObject_HEAD std::unique_ptr<VectorDB> db;
};

auto py_string(PyObject *obj) -> const char *
{
    if (!PyUnicode_Check(obj))
    {
        PyErr_SetString(PyExc_TypeError, "Expected a string");
        return nullptr;
    }
    return PyUnicode_AsUTF8(obj);
}

bool py_to_float_vector(PyObject *obj, std::vector<float> &out)
{
    PyObject *seq = PySequence_Fast(obj, "Expected a sequence of floats");
    if (seq == nullptr)
    {
        return false;
    }

    const Py_ssize_t len = PySequence_Fast_GET_SIZE(seq);
    out.clear();
    out.reserve(static_cast<std::size_t>(len));

    PyObject **items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < len; ++i)
    {
        double value = PyFloat_AsDouble(items[i]);
        if (PyErr_Occurred() != nullptr)
        {
            Py_DECREF(seq);
            return false;
        }
        out.push_back(static_cast<float>(value));
    }

    Py_DECREF(seq);
    return true;
}

PyObject *vector_int_to_list(const std::vector<int> &values)
{
    PyObject *result = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (result == nullptr)
    {
        return nullptr;
    }

    for (Py_ssize_t i = 0; i < static_cast<Py_ssize_t>(values.size()); ++i)
    {
        PyObject *item = PyLong_FromLong(values[static_cast<std::size_t>(i)]);
        if (item == nullptr)
        {
            Py_DECREF(result);
            return nullptr;
        }
        PyList_SET_ITEM(result, i, item);
    }

    return result;
}

PyObject *translate_cpp_error()
{
    try
    {
        throw;
    }
    catch (const std::invalid_argument &exc)
    {
        PyErr_SetString(PyExc_ValueError, exc.what());
    }
    catch (const std::exception &exc)
    {
        PyErr_SetString(PyExc_RuntimeError, exc.what());
    }
    return nullptr;
}

int PyVectorDB_init(PyVectorDB *self, PyObject *args, PyObject *kwargs)
{
    static const char *kwlist[] = {"dim", "M", "ef_construction", "ef_search", "metric", nullptr};

    Py_ssize_t dim = 0;
    int M = 16;
    int ef_construction = 200;
    int ef_search = 50;
    const char *metric_name = "l2";

    if (!PyArg_ParseTupleAndKeywords(
            args,
            kwargs,
            "n|iiis",
            const_cast<char **>(kwlist),
            &dim,
            &M,
            &ef_construction,
            &ef_search,
            &metric_name))
    {
        return -1;
    }

    distance::Metric metric = distance::Metric::L2;
    if (std::string(metric_name) == "cosine")
    {
        metric = distance::Metric::Cosine;
    }
    else if (std::string(metric_name) != "l2")
    {
        PyErr_SetString(PyExc_ValueError, "metric must be 'l2' or 'cosine'");
        return -1;
    }

    try
    {
        self->db = std::make_unique<VectorDB>(
            static_cast<std::size_t>(dim), M, ef_construction, ef_search, metric);
    }
    catch (...)
    {
        translate_cpp_error();
        return -1;
    }

    return 0;
}

void PyVectorDB_dealloc(PyVectorDB *self)
{
    self->db.reset();
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject *>(self));
}

PyObject *PyVectorDB_insert(PyVectorDB *self, PyObject *arg)
{
    std::vector<float> vec;
    if (!py_to_float_vector(arg, vec))
    {
        return nullptr;
    }

    try
    {
        self->db->insert(vec);
    }
    catch (...)
    {
        return translate_cpp_error();
    }

    Py_RETURN_NONE;
}

PyObject *PyVectorDB_search(PyVectorDB *self, PyObject *args, PyObject *kwargs)
{
    static const char *kwlist[] = {"query", "k", nullptr};

    PyObject *query_obj = nullptr;
    int k = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "Oi", const_cast<char **>(kwlist), &query_obj, &k))
    {
        return nullptr;
    }

    std::vector<float> query;
    if (!py_to_float_vector(query_obj, query))
    {
        return nullptr;
    }

    try
    {
        return vector_int_to_list(self->db->search(query, k));
    }
    catch (...)
    {
        return translate_cpp_error();
    }
}

PyObject *PyVectorDB_save(PyVectorDB *self, PyObject *arg)
{
    const char *path = py_string(arg);
    if (path == nullptr)
    {
        return nullptr;
    }

    try
    {
        self->db->save(path);
    }
    catch (...)
    {
        return translate_cpp_error();
    }

    Py_RETURN_NONE;
}

PyObject *PyVectorDB_load(PyVectorDB *self, PyObject *arg)
{
    const char *path = py_string(arg);
    if (path == nullptr)
    {
        return nullptr;
    }

    try
    {
        self->db->load(path);
    }
    catch (...)
    {
        return translate_cpp_error();
    }

    Py_RETURN_NONE;
}

PyObject *PyVectorDB_size(PyVectorDB *self, PyObject *)
{
    return PyLong_FromSize_t(self->db->size());
}

PyObject *PyVectorDB_dimension(PyVectorDB *self, PyObject *)
{
    return PyLong_FromSize_t(self->db->dimension());
}

PyObject *PyVectorDB_max_level(PyVectorDB *self, PyObject *)
{
    return PyLong_FromLong(self->db->max_level());
}

PyObject *PyVectorDB_ef_search(PyVectorDB *self, PyObject *)
{
    return PyLong_FromLong(self->db->ef_search());
}

PyMethodDef vector_db_methods[] = {
    {"insert", reinterpret_cast<PyCFunction>(PyVectorDB_insert), METH_O, PyDoc_STR("Insert a vector.")},
    {"search", reinterpret_cast<PyCFunction>(PyVectorDB_search), METH_VARARGS | METH_KEYWORDS, PyDoc_STR("Search nearest neighbors.")},
    {"save", reinterpret_cast<PyCFunction>(PyVectorDB_save), METH_O, PyDoc_STR("Save the index.")},
    {"load", reinterpret_cast<PyCFunction>(PyVectorDB_load), METH_O, PyDoc_STR("Load the index.")},
    {"size", reinterpret_cast<PyCFunction>(PyVectorDB_size), METH_NOARGS, PyDoc_STR("Return number of vectors.")},
    {"dimension", reinterpret_cast<PyCFunction>(PyVectorDB_dimension), METH_NOARGS, PyDoc_STR("Return vector dimension.")},
    {"max_level", reinterpret_cast<PyCFunction>(PyVectorDB_max_level), METH_NOARGS, PyDoc_STR("Return highest HNSW level.")},
    {"ef_search", reinterpret_cast<PyCFunction>(PyVectorDB_ef_search), METH_NOARGS, PyDoc_STR("Return ef_search parameter.")},
    {nullptr, nullptr, 0, nullptr},
};

PyTypeObject vector_db_type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_microvectordb",
    "Native bindings for the Micro VectorDB C++ engine.",
    -1,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};
} // namespace

PyMODINIT_FUNC PyInit__microvectordb()
{
    vector_db_type.tp_name = "microvectordb._microvectordb.VectorDB";
    vector_db_type.tp_basicsize = sizeof(PyVectorDB);
    vector_db_type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
    vector_db_type.tp_doc = "C++ backed vector database.";
    vector_db_type.tp_new = PyType_GenericNew;
    vector_db_type.tp_init = reinterpret_cast<initproc>(PyVectorDB_init);
    vector_db_type.tp_dealloc = reinterpret_cast<destructor>(PyVectorDB_dealloc);
    vector_db_type.tp_methods = vector_db_methods;

    if (PyType_Ready(&vector_db_type) < 0)
    {
        return nullptr;
    }

    PyObject *module = PyModule_Create(&module_def);
    if (module == nullptr)
    {
        return nullptr;
    }

    Py_INCREF(&vector_db_type);
    if (PyModule_AddObject(module, "VectorDB", reinterpret_cast<PyObject *>(&vector_db_type)) < 0)
    {
        Py_DECREF(&vector_db_type);
        Py_DECREF(module);
        return nullptr;
    }

    return module;
}
